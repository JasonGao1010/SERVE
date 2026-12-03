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


PROTOCOL = "stu206-cohort-v2"


def matched_recall(positives, wrong):
    """Apply the same fractional cutoff tie acceptance to both populations."""
    n = len(positives)
    pivot = n - (19*n + 19)//20
    threshold = np.partition(positives, pivot)[pivot]
    above = int(np.count_nonzero(positives > threshold))
    tied = int(np.count_nonzero(positives == threshold))
    fraction = (19*n - 20*above)/(20*tied)
    wrong_above = int(np.count_nonzero(wrong > threshold))
    wrong_tied = int(np.count_nonzero(wrong == threshold))
    return dict(scope="STU 206 frames 360-448, valid fine labels", threshold=float(threshold),
                ood_count=n, ood_above=above, ood_tied=tied, tie_acceptance=fraction,
                inclusive_ood_recall=(above+tied)/n, achieved_weighted_recall=(above+fraction*tied)/n,
                id_wrong_count=len(wrong), wrong_above=wrong_above, wrong_tied=wrong_tied,
                id_wrong_fpr=(wrong_above+fraction*wrong_tied)/len(wrong) if len(wrong) else None)


@torch.inference_mode()
def normal_cohort(model, destination, reference, positives):
    records = p.stu_normal_split()[1]
    identity = p.identity(records)
    if reference is not None:
        meta = json.loads((reference/"result.json").read_text())
        if (meta.get("protocol") != PROTOCOL or meta.get("checkpoint_sha256") != p.BASELINE_SHA
                or meta.get("normal_population") != identity):
            raise ValueError("Expected the original AGFormer normal diagnostic cohort")
        fixed = np.load(reference/"normal_wrong.npy", mmap_mode="r")
    else:
        if getattr(model, "checkpoint_sha256", None) != p.BASELINE_SHA:
            raise ValueError("A candidate requires the original AGFormer reference")
        fixed = None
    masks, selected, own_scores = [], [], []
    class_scores = {6: [], 9: []}
    confusion = np.zeros((19,19), dtype=np.int64)
    cursor = 0
    for record in records:
        raw = p.read_normal_record(record)
        valid = raw["fine"] >= 0
        truth = raw["fine"][valid].astype(np.int64)
        output = model.predict(p.to_device(p.voxelize(raw["xyzi"]), "cuda"))
        pred = output["semantic"].cpu().numpy()[valid]
        score = output["score"].cpu().numpy()[valid]
        if not np.isfinite(score).all():
            raise ValueError("Invalid normal diagnostic scores")
        own = pred != truth
        stop = cursor + len(truth)
        if fixed is None:
            masks.append(own)
        selected.append(score[own if fixed is None else fixed[cursor:stop]])
        own_scores.append(score[own])
        confusion += np.bincount(19*truth+pred, minlength=361).reshape(19,19)
        for k, chunks in class_scores.items():
            chunks.append(score[truth == k])
        cursor = stop
    if fixed is None:
        np.save(destination/"normal_wrong.npy", np.concatenate(masks))
    elif fixed.shape != (cursor,) or fixed.dtype != np.bool_:
        raise ValueError("Invalid baseline cohort mask")
    wrong = np.concatenate(selected)
    np.save(destination/"fixed_wrong_scores.npy", wrong)
    union = confusion.sum(0)+confusion.sum(1)-confusion.diagonal()
    fixed_rate = matched_recall(positives, wrong)
    class_rates = {}
    for k, name in ((6, "bicyclist"), (9, "parking")):
        scores = np.concatenate(class_scores[k])
        above = int(np.count_nonzero(scores > fixed_rate["threshold"]))
        tied = int(np.count_nonzero(scores == fixed_rate["threshold"]))
        fp = above + fixed_rate["tie_acceptance"] * tied
        class_rates[name] = dict(points=len(scores), above=above, tied=tied,
                                 weighted_false_positives=fp, fpr=fp/len(scores) if len(scores) else None)
    return dict(protocol=PROTOCOL, normal_population=identity, fixed_reference_checkpoint=p.BASELINE_SHA,
                normal_known_miou=float(np.mean(confusion.diagonal()[union>0]/union[union>0])),
                normal_valid_count=cursor, normal_confusion=confusion.tolist(),
                matched_recall=matched_recall(positives,np.concatenate(own_scores)),
                reference_matched_recall=fixed_rate, normal_class_false_positives=class_rates)


@torch.inference_mode()
def evaluate(model, manifest, destination, reference=None):
    data = p.Scans(manifest)
    count = sum(r["normal"] + r["anomaly"] for r in data.records)
    p.disk_check(5 * count + 60000000, destination)
    destination.mkdir(parents=True, exist_ok=False)
    def array(name, dtype):
        return np.lib.format.open_memmap(destination / (name + ".npy"), mode="w+", dtype=dtype, shape=(count,))
    scores, labels = array("scores", "<f4"), array("labels", "i1")
    calculator = PointOODMetricsCalculator()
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
        stop = cursor + len(values)
        scores[cursor:stop], labels[cursor:stop] = values, binary
        cursor = stop
    if cursor != count:
        raise ValueError("Validation point count changed")
    for arr in (scores, labels):
        arr.flush()
    # Exact pooled ranks, including ties and the official strictly >95% ROC rule.
    metrics = p.rank_metrics(scores[labels == 0], scores[labels == 1])
    positives = scores[labels == 1]
    return dict(metrics=metrics, scans=len(data), points=count,
                inference_ms_per_scan=1000 * inference_seconds / len(data),
                achieved_ood_recall=float(np.mean(positives >= metrics["threshold"])),
                manifest_sha256=manifest["sha256"], variant=model.variant,
                **normal_cohort(model, destination, reference, positives))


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
             appearance_result=None, geometry_result=None, screen=False):
    full = p.load_manifest(p.VALIDATION, "val")
    manifest = p.subset_manifest(full, [i for i,r in enumerate(full["records"]) if r["eligible"]])
    if manifest["sha256"] != "8aa4e8d9313f7931f01c31ee65984e0bfab5d5a62ee9aaa6d76cd2cd132ca654":
        raise ValueError("Validation manifest changed")
    if not full_validation:
        manifest = p.development_population(full)
    if screen:
        manifest = p.screen_population(dev=manifest)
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
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument("--full", action="store_true")
    scope.add_argument("--screen", action="store_true")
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
                 args.appearance_result, args.geometry_result, args.screen)
    else:
        cli.error("Supply --checkpoint for evaluation or --recovery-controls for saved predictions")
