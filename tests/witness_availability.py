"""Estimate three-scan registration probability from geometry on all ordinary normal queries."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tail
from tail import train, p


def panel(folder, split, records):
    fields = ("frame", "slot", "peer_valid", "peer_slot", "third_slot", "peer_label", "ordinary_weight")
    with np.load(folder / "cohort.npz") as archive:
        keep = archive["ordinary"] & (archive["split"] == split)
        data = {k: archive[k][keep] for k in fields}
    features = np.empty((len(data["frame"]), 9))
    for frame in np.unique(data["frame"]):
        raw, second, third = [p.read_normal_record(records[frame-i]) for i in range(3)]
        mask = data["frame"] == frame
        rows = np.searchsorted(raw["slots"], data["slot"][mask])
        eligible = np.flatnonzero(raw["normal"])
        draw = np.random.default_rng([206, int(frame), 4191]).choice(eligible, min(len(eligible), 1024), replace=False)
        np.testing.assert_array_equal(rows, np.sort(draw))
        np.testing.assert_array_equal(raw["slots"][rows], data["slot"][mask])
        actual = tail.patch_witness(raw, second, third, rows)
        for k in ("peer_valid", "peer_slot", "third_slot", "peer_label"):
            np.testing.assert_array_equal(actual[k], data[k][mask])
        xyz = raw["xyzi"][:, :3]
        features[mask, :8] = train.measured_support(xyz)[rows]
        features[mask, 8] = np.log1p(np.linalg.norm(xyz[rows], axis=1))
    return features, data["peer_valid"].astype(float), data["frame"]


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT / "assets/runs"
    _, records = tail.frames()
    x, y, _ = panel(root / "normal-tail", 1, records)
    center, scale = x.mean(0), np.maximum(x.std(0), 1.e-8)
    def design(x):
        z = (x-center)/scale
        return np.column_stack((np.ones(len(z)), z))
    design_fit = design(x)
    # Equal frame weight follows from the fixed 1024 ordinary draws per frame.
    def objective(beta):
        z = design_fit @ beta
        reg = beta.copy()
        reg[0] = 0.
        return (np.mean(np.logaddexp(0., z)-y*z)+.0005*(reg@reg),
                design_fit.T@(expit(z)-y)/len(y)+.001*reg)
    fit = minimize(objective, np.zeros(design_fit.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    result = dict(fit_rows=len(y), fit_positive=int(y.sum()), panels={})
    for name in ("normal-tail", "normal-tail-later"):
        xh, yh, frames = panel(root/name, 2, records)
        logits = design(xh) @ fit.x
        shuffled = logits.copy()
        for f in np.unique(frames):
            mask = frames == f
            shuffled[mask] = np.random.default_rng([206, int(f), 98]).permutation(logits[mask])
        metrics = {}
        for key, z in dict(constant=np.full(len(yh), logit(y.mean())), geometry=logits, shuffled=shuffled).items():
            prob = expit(z)
            metrics[key] = dict(logloss=float(np.mean(np.logaddexp(0., z)-yh*z)),
                                brier=float(np.mean((prob-yh)**2)), mean=float(prob.mean()))
        bins = [dict(n=len(ix), predicted=float(expit(logits[ix]).mean()), observed=float(yh[ix].mean()))
                for ix in np.array_split(np.argsort(logits, kind="stable"), 5)]
        result["panels"][name] = dict(n=len(yh), positive=int(yh.sum()), models=metrics, quintiles=bins)
    p.write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
