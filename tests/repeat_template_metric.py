"""Test whether a genuine repeat metric transfers from patch matching to four enrolled prototypes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import torch

from repeat_metric import factors
from registered_retrieval import train, p


@torch.inference_mode()
def members(model, host, data, records):
    ids = np.empty((len(data["frame"]), 4), np.int64)
    for mask, enc, rows in train.registered_encodings(model, host, data, records):
        ids[mask] = model.retrieve(enc)[3][rows].cpu().numpy()
    return ids


def distances(data, centers, chol):
    shape = centers.shape
    def square(obs):
        delta = (data[obs][:, None] - centers).reshape(-1, shape[-1])
        return (solve_triangular(chol, delta.T, lower=True)**2).sum(0).reshape(shape[:2])
    return square("measured"), square("peer_measured")


def scores(d2, scale, chol):
    x, y = [-v/(2*scale) for v in d2]
    log_post = x-logsumexp(x, axis=1, keepdims=True)
    n = len(chol)
    constant = .5*n*np.log(2*np.pi*scale) + np.log(chol.diagonal()).sum()
    return (constant-logsumexp(log_post+y, axis=1))/n, np.exp(log_post)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT/"assets/runs"
    model = train.load_model(train.DEFAULT_CHECKPOINT)
    profile = model.shortlist.verifier.compatibility
    bank = profile.profiles.cpu().numpy().astype(float)
    fit, probe, _ = p.normal_populations()
    records = dict(fit+probe)
    host = p.FrozenHost()
    inputs = {}
    for key, folder, split in (("fit","normal-tail",1),("early","normal-tail",2),("later","normal-tail-later",2)):
        d = train.registered_panel(root/folder, split, records)
        ids = members(model, host, d, records)
        inputs[key] = (d, bank[ids])
        if split==2:
            reference=json.loads((root/"metric-field/registered-outcomes.json").read_text())["panels"][folder]["frames"]
            euclidean=((bank[ids]-d["peer_measured"][:,None])/profile.scale.cpu().numpy())**2
            cost=np.log(4)-logsumexp(-euclidean.mean(2)/2,axis=1)
            for f in np.unique(d["frame"]):
                mask=d["frame"]==f
                np.testing.assert_allclose(np.average(cost[mask],weights=d["ordinary_weight"][mask]),
                                           reference[str(f)]["deployed"]["physical"],atol=1.e-7,rtol=1.e-7)
    fit_data, centers = inputs["fit"]
    scale, shapes = factors(fit_data)
    shapes = {k: scale[:,None]*v for k,v in shapes.items() if k.startswith("repeat")}
    shapes["inherited"] = np.diag(profile.scale.cpu().numpy().astype(float))
    # The same unknown overall variance is fitted once for every shape on optimizer data.
    result = {}
    for k, chol in shapes.items():
        d2 = distances(fit_data, centers, chol)
        def loss(log_scale):
            nll,_ = scores(d2, np.exp(log_scale), chol)
            return np.average(nll, weights=fit_data["ordinary_weight"])
        opt = minimize_scalar(loss, method="bounded", bounds=(-10.,10.))
        assert opt.success and abs(opt.x)<9.95
        variance = np.exp(opt.x)
        result[k] = dict(variance=float(variance), fit_nll=float(opt.fun), panels={})
        for key in ("early","later"):
            d, c = inputs[key]
            nll, prob = scores(distances(d,c,chol),variance,chol)
            prediction = (prob[:,:,None]*c).sum(1)
            error = (((prediction-d["peer_measured"])/profile.scale.cpu().numpy())**2).mean(1)
            per_frame = []
            for f in np.unique(d["frame"]):
                m = d["frame"]==f
                per_frame.append([float(np.average(v[m],weights=d["ordinary_weight"][m])) for v in (nll,error)])
            result[k]["panels"][key] = np.mean(per_frame,axis=0).tolist()
    p.write_json(output, result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
