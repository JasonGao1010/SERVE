"""Evaluate a SERVE checkpoint on the fixed development subset or full STU validation set."""
import argparse
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import prepare as p
from .predict import load_model


def validate(checkpoint, destination, full_validation):
    checkpoint = checkpoint.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    full = p.load_manifest(p.VALIDATION, "val")
    indices = [i for i, r in enumerate(full["records"]) if r["eligible"]]
    manifest = p.subset_manifest(full, indices)
    config = json.loads((p.ROOT / "config.json").read_text())
    if manifest["sha256"] != config["portable_population_sha256"]:
        raise ValueError("Validation manifest changed")
    if not full_validation:
        manifest = p.development_population(full)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Disk headroom must be measured on the volume receiving the prediction arrays.
    os.chdir(destination.parent)
    model = load_model(checkpoint)
    outcome = p.evaluate(model, manifest, destination)
    outcome.update(
        scope="All eligible STU validation scans" if full_validation else "Fixed 320-frame STU development subset",
        checkpoint_sha256=p.digest(checkpoint),
    )
    p.write_json(destination / "result.json", outcome)
    print(json.dumps(outcome["metrics"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=p.ROOT / "model.pt")
    parser.add_argument("--full", action="store_true", help="Evaluate all eligible validation scans.")
    args = parser.parse_args()
    with threadpool_limits(limits=p.THREADS):
        validate(args.checkpoint, args.output, args.full)
