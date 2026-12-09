"""Estimate repeat noise in measured geometry and identify real peer patches among similar normals."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import p, registered_panel


def factors(fit):
    a, b = [fit[k].astype(float) for k in ("measured", "peer_measured")]
    w = fit["ordinary_weight"].astype(float)
    w /= w.sum()
    mu = ((a+b)*w[:, None]).sum(0)/2
    scale = np.sqrt((((a-mu)**2+(b-mu)**2)*w[:, None]).sum(0)/2)
    a, b = (a-mu)/scale, (b-mu)/scale
    pop = (a*w[:, None]).T@a + (b*w[:, None]).T@b
    diff = a-b
    repeat = (diff*w[:, None]).T@diff
    result = {}
    for name, cov in dict(population=pop, repeat=repeat).items():
        for shape, matrix in dict(diagonal=np.diag(np.diag(cov)), full=cov).items():
            result[name+"_"+shape] = np.linalg.cholesky(matrix + 1.e-4*np.eye(len(scale)))
    return scale, result


def matched_candidates(xyz,label):
    ranges = np.linalg.norm(xyz, axis=1)
    contests = []
    sources = []
    for i in np.flatnonzero(label>=0):
        eligible = (label==label[i]) & (np.floor(ranges/5)==np.floor(ranges[i]/5))
        eligible &= np.linalg.norm(xyz-xyz[i], axis=1)>1.4
        inds = np.flatnonzero(eligible)
        if len(inds)>=7:
            near = inds[np.argsort(np.abs(ranges[inds]-ranges[i]), kind="stable")[:7]]
            contests.append(np.r_[i, near])
            sources.append(i)
    if not sources:
        raise ValueError("No matched physical retrieval sets in held frame")
    return np.asarray(sources),np.asarray(contests)


def evaluate(data, records, scale, fits):
    a, b = [data[k].astype(float)/scale for k in ("measured", "peer_measured")]
    out = {k: [] for k in fits}
    for frame in np.unique(data["frame"]):
        take = np.flatnonzero(data["frame"] == frame)
        peer = p.read_normal_record(records[frame-1])
        rows = np.searchsorted(peer["slots"], data["peer_slot"][take])
        np.testing.assert_array_equal(peer["slots"][rows], data["peer_slot"][take])
        xyz = peer["xyzi"][rows, :3]
        label = data["peer_label"][take]
        allowed = peer["allowed"][rows]
        np.testing.assert_array_equal(label, np.where(allowed.any(1), allowed.argmax(1), -1))
        sources,contests = matched_candidates(xyz,label)
        w = data["ordinary_weight"][take]
        for k, chol in fits.items():
            za, zb = [solve_triangular(chol, x[take].T, lower=True).T for x in (a,b)]
            nll = (.5*((za-zb)**2).sum(1) + np.log(chol.diagonal()).sum()
                   + len(scale)*np.log(2*np.pi)/2 + np.log(scale).sum()) / len(scale)
            d2 = ((za[sources, None]-zb[np.asarray(contests)])**2).sum(2)
            less = (d2 < d2[:, :1]).sum(1)
            tied = (d2 == d2[:, :1]).sum(1)
            out[k].append(dict(frame=int(frame), n=len(take), eligible=len(sources), nll=float(np.average(nll,weights=w)),
                               top1=float(np.mean((less==0)/tied)), rank=float(np.mean(1+less+(tied-1)/2))))
    return out


def run(output):
    if output.exists():
        raise FileExistsError(output)
    fit, probe, _ = p.normal_populations()
    records = dict(fit+probe)
    root = p.ROOT/"assets/runs"
    scale, models = factors(registered_panel(root/"normal-tail", 1, records))
    result = {}
    for name in ("normal-tail", "normal-tail-later"):
        d = registered_panel(root/name, 2, records)
        result[name] = evaluate(d, records, scale, models)
    p.write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
