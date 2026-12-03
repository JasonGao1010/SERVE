"""Reproduce full-validation metrics, verify the reference scan, or refit the added heads."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import prepare as p
from .predict import load_model
from .model import NeighborFit


def check_frame(scores, record):
    example = record["verification_frame"]
    frame = p.read_scan(
        example["scan"],
        example["label"],
        expected=(example["scan_sha256"], example["label_sha256"]),
    )
    slots = np.flatnonzero(p.point_targets(frame) >= 0)
    if scores.stat().st_size != len(frame.actual) * 4:
        raise ValueError("Expected exactly one little-endian float32 per original slot")
    values = np.fromfile(scores, dtype="<f4")
    if not np.isfinite(values).all() or np.any(values[~frame.actual] != 0):
        raise ValueError("Output does not preserve the original scan slots")
    for name, vector in [
        ("eligible_slots", slots.astype("<i8")),
        ("eligible_scores", values[slots]),
    ]:
        if hashlib.sha256(vector.tobytes()).hexdigest() != example[name + "_sha256"]:
            raise ValueError(f"Archived {name} disagrees with the output")
    print(
        f"Bitwise agreement on {len(slots):,} evaluated returns in {len(values):,} original slots."
    )


def validate(destination, record):
    if destination.exists():
        raise FileExistsError(destination)
    full = p.load_manifest(p.VALIDATION, "val")
    indices = [i for i, r in enumerate(full["records"]) if r["eligible"]]
    manifest = p.subset_manifest(full, indices)
    if manifest["sha256"] != record["portable_population_sha256"]:
        raise ValueError("Validation manifest changed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Disk headroom must be measured on the volume receiving the prediction arrays.
    os.chdir(destination.parent)
    model = load_model(p.ROOT / "model.pt")
    outcome = p.evaluate(model, manifest, destination)
    outcome.update(
        scope="All eligible STU validation scans",
        checkpoint_sha256=record["model_sha256"],
    )
    p.write_json(destination / "result.json", outcome)
    print(json.dumps(outcome["metrics"], indent=2))


def refit(destination):
    if destination.exists():
        raise FileExistsError(destination)
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    experiment = NeighborFit(p.stu_normal_split())
    weights = torch.load(
        p.ROOT / "intermediate.pt", map_location="cpu", weights_only=True
    )
    experiment.load_retained(weights)
    if (
        experiment.needs_view_fit
        or experiment.needs_context_fit
        or not experiment.needs_support_fit
        or not experiment.needs_fine_fit
    ):
        raise ValueError("Unexpected intermediate checkpoint")
    experiment.warmup()
    experiment.step(0, 0)
    experiment.finish()
    with destination.open("xb") as handle:
        torch.save(experiment.model.state_dict(), handle)
    final = torch.load(p.ROOT / "model.pt", map_location="cpu", weights_only=True)
    state = experiment.model.cpu().state_dict()
    changed = [name for name in state if not torch.equal(state[name], final[name])]
    print(
        f"{len(state) - len(changed)}/{len(state)} tensors match the distributed final state."
    )
    if changed:
        raise ValueError("Refitted tensors differ: " + ", ".join(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for command, arg in [
        ("check-frame", "scores"),
        ("validate", "directory"),
        ("refit", "checkpoint"),
    ]:
        tasks.add_parser(command).add_argument(arg, type=Path)
    args = parser.parse_args()
    config = json.loads((p.ROOT / "config.json").read_text())
    if (
        p.digest(p.INITIAL) != p.INITIAL_SHA
        or p.digest(p.ROOT / "model.pt") != config["model_sha256"]
    ):
        raise ValueError("Model weights changed")
    with threadpool_limits(limits=p.THREADS):
        if args.task == "check-frame":
            check_frame(args.scores, config)
        elif args.task == "validate":
            validate(args.directory.resolve(), config)
        else:
            if p.digest(p.ROOT / "intermediate.pt") != config["intermediate_sha256"]:
                raise ValueError("Intermediate weights changed")
            refit(args.checkpoint)
