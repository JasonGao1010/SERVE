"""Fit SERVE on normal STU scans and save the candidate checkpoint."""
import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from . import prepare as p
from .model import NeighborFit


def train(checkpoint, destination, refit_context):
    if destination.exists():
        raise FileExistsError(destination)
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    experiment = NeighborFit(p.stu_normal_split(), refit_context=refit_context)
    weights = torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )
    experiment.load_retained(weights)
    experiment.warmup()
    experiment.step(0, 0)
    experiment.finish()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        torch.save(experiment.model.state_dict(), handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=p.ROOT / "model.pt")
    parser.add_argument("--refit-context", action="store_true",
                        help="Refit the context predictor and dependent support heads.")
    args = parser.parse_args()
    with threadpool_limits(limits=p.THREADS):
        train(args.checkpoint, args.output, args.refit_context)
