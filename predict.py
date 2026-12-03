"""Produce STU point scores in original input-slot order using the fitted detector."""

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import prepare as p
from model import Model


def load_model(checkpoint):
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Model().cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model


def prepare_input(path):
    raw = Path(path).read_bytes()
    if not raw or len(raw) % 16:
        raise ValueError("Expected nonempty little-endian float32 XYZI records")
    points = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite scan")
    actual = np.any(points[:, :3] != 0, axis=1)
    inputs = p.to_device(p.voxelize(points[actual]), "cuda") if actual.any() else None
    return actual, inputs


@torch.inference_mode()
def predict(model, path):
    actual, inputs = prepare_input(path)
    result = np.zeros(len(actual), "<f4")
    if inputs is not None:
        result[actual] = model.predict(inputs)["score"].float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "model.pt")
    args = cli.parse_args()
    with threadpool_limits(limits=p.THREADS):
        scores = predict(load_model(args.checkpoint), args.scan)
    with args.output.open("xb") as handle:
        scores.tofile(handle)
