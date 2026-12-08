"""Local identifiability of the centered template utility on real mapped fit centers."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


@torch.no_grad()
def measure(cohort, checkpoint):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = train.FunctionPreservingATG(saved["native_width"], saved["classes"], saved["width"]).eval()
    train.restore_unified(model, saved["model"])
    v = model.shortlist.verifier
    if v.response_mode != train.INTRINSIC:
        raise ValueError("The rank diagnostic requires an intrinsic checkpoint")
    with np.load(cohort) as data:
        eligible = np.flatnonzero((data["split"] == 1) & (data["label"] >= 0))
        rows = eligible[np.linspace(0, len(eligible) - 1, min(len(eligible), 4096), dtype=int)]
        x, ids, q, keys, measured, neighborhood, appearance = (
            torch.from_numpy(data[k][rows]) for k in
            ("x", "ids", "query", "keys", "measured", "neighborhood", "host_prob"))
    z = (x - v.mean) / v.scale
    distance = z[:, -4:]
    query = q[:, None].expand_as(keys)
    h = v.match(torch.cat((query * keys, keys - query, v.distance(distance[:, :, None])), dim=2))
    f = v.relation.features(ids, appearance, x[:, :-13], distance, v.compatibility, measured, neighborhood)
    condition = torch.stack((torch.ones_like(distance), distance,
                             torch.nn.functional.cosine_similarity(query, keys, dim=2)), dim=2)
    physical = v.compatibility.design(measured, neighborhood, ids)
    design = (condition.double()[:, :, :, None] * physical.double()[:, :, None, :]).flatten(2)[:, :, 1:]
    # Differentiate the real-valued function at the frozen FP32 input features.
    t = torch.tanh(f.double() @ v.relation.modulation.double())
    hidden = h.double() * t.exp()
    gate_derivative = v.output.weight.double() * hidden * (1 - t.square())
    modulation = (f.double()[:, :, :, None] * gate_derivative[:, :, None, :]).flatten(2)
    jacobian = torch.cat((design.double(), hidden, modulation), dim=2)
    jacobian = (jacobian - jacobian.mean(1, keepdim=True)).flatten(0, 1).numpy()
    with torch.enable_grad():
        n = min(len(rows), 32)
        surprise = v.pair_state(x[:n], ids[:n], q[:n], keys[:n], measured=measured[:n],
                                neighborhood=neighborhood[:n], host_prob=appearance[:n])[0]
        weights = torch.randn(surprise.shape, generator=torch.Generator().manual_seed(206))
        gradients = torch.autograd.grad((surprise * weights).sum(),
                                        (v.output.measured, v.output.weight, v.relation.modulation))
        reference = torch.cat([g.flatten() for g in gradients]).double().numpy()
    actual = jacobian[:4*n].T @ weights.flatten().double().numpy()
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    if error > 1.e-5:
        raise ValueError("Analytic design disagrees with the deployed operator's gradient")
    norms = np.linalg.norm(jacobian, axis=0)
    scaled = jacobian / np.where(norms > 0, norms, 1.)
    # SVD of the design itself avoids squaring its condition number.
    with threadpool_limits(limits=1):
        singular = np.linalg.svd(scaled, compute_uv=False)
    tolerance = singular[0] * max(scaled.shape) * np.finfo(np.float64).eps
    return dict(centers=len(rows), terms=scaled.shape[0], coordinates=scaled.shape[1],
                zero_columns=int((norms == 0).sum()), numeric_rank=int((singular > tolerance).sum()),
                rank_tolerance=float(tolerance), largest=float(singular[0]), smallest=float(singular[-1]),
                relative_rank={str(t): int((singular > t * singular[0]).sum()) for t in (1e-4, 1e-6, 1e-8)},
                gradient_relative_error=float(error), source=train.p.digest(checkpoint))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cohort", type=Path, default=train.p.ROOT / "assets/runs/normal-tail/cohort.npz")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train.p.write_json(args.output, measure(args.cohort, args.checkpoint))
