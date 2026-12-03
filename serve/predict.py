"""Produce STU point scores in original input-slot order using the fitted detector."""

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import prepare as p
from train import AGFormer, model_revision


def load_model(checkpoint):
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Older diagnostic payloads contain a NumPy float64 scalar.
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") not in ("agformer-1", "agformer-2"):
        raise ValueError("Prediction requires a trained AGFormer checkpoint")
    legacy = saved["format"] == "agformer-1"
    if not legacy:
        if not isinstance(saved.get("source_commit"), str):
            raise ValueError("Missing checkpoint source revision")
        # The original baseline predates the evaluation-only protocol migration.
        source = ("239dc00fd8a0688fe2a06233368d2c34f14e13ff" if p.digest(checkpoint) == p.BASELINE_SHA
                  else saved["source_commit"])
        model_revision(source)
    model = AGFormer(saved["variant"], legacy_single=True) if legacy else AGFormer(saved["variant"])
    model.load_state_dict(saved["model"])
    model.checkpoint_sha256 = p.digest(checkpoint)
    model.source_commit = saved.get("source_commit")
    model.settings = saved.get("settings", {})
    model.threshold = float(saved["threshold"])
    if not np.isfinite(model.threshold):
        raise ValueError("Invalid normal calibration threshold")
    model.cuda().eval()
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
def predict(model, path, *, details=False):
    actual, inputs = prepare_input(path)
    result = np.zeros(len(actual), "<f4")
    semantic = np.full(len(actual), -1, dtype="<i2")
    if inputs is not None:
        output = model.predict(inputs)
        result[actual] = output["score"].float().cpu().numpy()
        semantic[actual] = output["semantic"].cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return (result, semantic, actual & (result > model.threshold)) if details else result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--semantic", type=Path, help="Write int16 known-class indices (-1 for empty slots)")
    cli.add_argument("--alarms", type=Path, help="Write uint8 calibrated alarms")
    args = cli.parse_args()
    paths = [v.resolve() for v in (args.output, args.semantic, args.alarms) if v]
    if len(set(paths)) != len(paths) or any(v.exists() for v in paths):
        cli.error("Output paths must be distinct and new")
    with threadpool_limits(limits=p.THREADS):
        scores, semantic, alarms = predict(load_model(args.checkpoint), args.scan, details=True)
    for path, values in ((args.output, scores), (args.semantic, semantic), (args.alarms, alarms)):
        if path:
            with path.open("xb") as handle:
                values.tofile(handle)
