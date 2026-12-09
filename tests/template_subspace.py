"""Test whether normal template spans distinguish repeatable appearance from acquisition noise."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from appearance_revisit import collect, peer_order, squared_cost, train, p


def directions(data, bank, rotation=None):
    u = data["u"]
    selected = cdist(u, bank, "sqeuclidean").argsort(axis=1, kind="stable")[:, :4]
    centers = bank[selected]
    origin = centers.mean(1)
    residual = u - origin
    # Subtract the fourth anchor to obtain at most three independent directions.
    basis = centers[:, :3] - centers[:, 3:]
    _, singular, axes = np.linalg.svd(basis, full_matrices=False)
    valid = singular > np.finfo(float).eps * bank.shape[1] * singular[:, :1]
    if rotation is not None:
        axes = axes @ rotation
    projected = np.einsum("nij,nj->ni", axes, residual) * valid
    parallel = np.einsum("ni,nij->nj", projected, axes)
    transverse = residual - parallel
    np.testing.assert_allclose((transverse * parallel).sum(1), 0., atol=1.e-10)
    return origin, parallel, transverse


def estimate(components, target, common):
    center, parallel, transverse = components
    parts = (parallel + transverse,) if common else (parallel, transverse)
    coefficients = [float(np.clip(np.sum((target-center)*v)/np.sum(v*v), 0, 1)) for v in parts]
    if common:
        coefficients *= 2
    mean = center + coefficients[0]*parallel + coefficients[1]*transverse
    variance = np.square(target-mean).sum(1).mean()
    return coefficients, float(variance)


def measure(data, bank, mean, variance):
    truth = squared_cost(data["u"], data["v"], 0., bank)
    pred = squared_cost(data["u"], mean, .5*variance, bank)
    real, fitted = [np.sqrt(np.partition(v, 3, axis=1)[:, 3]) for v in (truth, pred)]
    err = np.abs(real-fitted)
    coord = np.square(data["v"]-mean).sum(1)
    frames = []
    for f in np.unique(data["frame"]):
        rows = data["frame"] == f
        upper = rows & (real >= np.quantile(real[rows], .95))
        frames.append(dict(frame=int(f), n=int(rows.sum()), coordinate_mse=float(coord[rows].mean()),
                           radius_mae=float(err[rows].mean()), upper_mae=float(err[upper].mean())))
    return dict(frames=frames, **{k: float(np.mean([v[k] for v in frames]))
                                 for k in ("coordinate_mse", "radius_mae", "upper_mae")})


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT/"assets/runs"
    model, host = train.load_model(train.DEFAULT_CHECKPOINT), p.FrozenHost()
    fit, probe, _ = p.normal_populations()
    records = dict(fit+probe)
    enroll, scale, optimizer = train.normal_fit_groups(fit)
    excluded = {role[i][0] for role in (enroll,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    bank = model.appearance_memory.bank.detach().cpu().numpy()
    rot, _ = np.linalg.qr(np.random.default_rng(206).normal(size=(bank.shape[1],bank.shape[1])))
    data = collect(model,host,root/"normal-tail",1,records,set())
    assert set(data["frame"]).issubset(dict(optimizer))
    true, rotated = directions(data,bank), directions(data,bank,rot)
    index = peer_order(data,True)
    fitted = {k: estimate(v,target,common) for k,v,target,common in (
        ("span", true, data["v"], False), ("isotropic", true, data["v"], True),
        ("rotated", rotated, data["v"], False), ("shuffle", true, data["v"][index], False))}
    report = dict(parent=p.digest(train.DEFAULT_CHECKPOINT), pairs=len(index),
                  moved=int((index!=np.arange(len(index))).sum()), fit=fitted, panels={})
    for folder in ("normal-tail","normal-tail-later"):
        held = collect(model,host,root/folder,2,records,excluded)
        true, rotated = directions(held,bank), directions(held,bank,rot)
        scores = dict(source=measure(held,bank,held["u"],0.),
                      parent=measure(held,bank,held["alternate"],2*held["extra"]))
        for name,(weight,variance) in fitted.items():
            center, a, b = rotated if name=="rotated" else true
            scores[name] = measure(held,bank,center+weight[0]*a+weight[1]*b,variance)
        report["panels"][folder] = scores
    report["advance"] = all(all(scores["span"][k]<min(scores[n][k] for n in controls)
                                for k,controls in (("coordinate_mse",("source","rotated","isotropic","shuffle")),
                                                   ("radius_mae",("source","parent","rotated","isotropic","shuffle")),
                                                   ("upper_mae",("source","parent"))))
                            for scores in report["panels"].values())
    p.write_json(output,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
