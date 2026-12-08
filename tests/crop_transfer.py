"""Compare the actual crop teacher and full-scan field on the same normal source slots."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def run(output, *, full_quantiles=False):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT / "assets/runs"
    paths = [root/folder/"model.pt" for folder in ("metric-field", "registered-absolute", "registered-joint", "patch-joint")]
    models = [train.load_model(path) for path in paths]
    records = dict(p.normal_populations()[1])
    host = p.FrozenHost()
    result = dict(paths=[p.digest(path) for path in paths], frames={})
    for frame in (219, 249, 279, 309, 319, 329, 339, 349):
        raw = p.read_normal_record(records[frame])
        full = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        inputs = train.native_measurements(full, np.arange(len(full.ids)))
        rng = np.random.default_rng([206, frame, 719])
        centers = rng.choice(p.normal_queries(frame, raw), 6, replace=False)
        frame_rows = []
        for row in centers:
            center = full.xyz[row] @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
            crop, _, inside = train.unified_crop(raw, full, center)
            ix = np.flatnonzero(inside)
            ix = np.sort(rng.choice(ix, min(len(ix), 256), replace=False))
            orig = np.searchsorted(full.ids, crop.ids[ix])
            np.testing.assert_array_equal(full.ids[orig], crop.ids[ix])
            frame_rows.append((crop, ix, orig))
        original = np.concatenate([r[2] for r in frame_rows])
        full_scores, crop_scores, pre_full, pre_crop = [], [], [], []
        for model in models:
            state = {}
            pred = model.predict_measurements(full, inputs, evidence=state)
            np.testing.assert_array_equal(pred["slots"], full.ids)
            assert torch.equal(pred["logits"], full.logits)
            full_scores.append(pred["score"][original].cpu().numpy())
            pre_full.append(state["point_before_region"][original, 0].cpu().numpy())
            quantiles = state["appearance_quantiles"]
            del state, pred
            scores, pre = [], []
            for crop, ix, _ in frame_rows:
                state = {}
                if full_quantiles:
                    sample, enc = model.encode_measurements(crop,train.native_measurements(crop,np.arange(len(crop.ids))))
                    pred = model.score_encoded(sample,enc,evidence=state,appearance_quantiles=quantiles)
                    pred["slots"] = crop.ids
                    assert torch.equal(state["appearance_quantiles"],quantiles)
                else:
                    pred = model.predict(crop, evidence=state)
                np.testing.assert_array_equal(pred["slots"], crop.ids)
                assert torch.equal(pred["logits"], crop.logits)
                scores.append(pred["score"][ix].cpu().numpy())
                pre.append(state["point_before_region"][ix, 0].cpu().numpy())
            crop_scores.append(np.concatenate(scores))
            pre_crop.append(np.concatenate(pre))
        f, c, pf, pc = map(np.asarray, (full_scores, crop_scores, pre_full, pre_crop))
        def mae(x):
            return np.abs(x).mean(1).tolist()
        result["frames"][frame] = dict(n=len(original), unique=len(np.unique(original)),
            full_parent_mae=mae(f-f[:1]), crop_parent_mae=mae(c-c[:1]),
            context_mae=mae(f-c), pre_region_context_mae=mae(pf-pc),
            region_increment_context_mae=mae((f-pf)-(c-pc)))
    p.write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full-quantiles",action="store_true")
    args=parser.parse_args()
    run(args.output,full_quantiles=args.full_quantiles)
