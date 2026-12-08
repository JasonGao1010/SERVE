"""Predict full-scan appearance location and width from acquisition geometry on normal scans."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p


def design(xyz):
    radius = np.linalg.norm(xyz, axis=1)
    return np.r_[np.log(len(radius)), np.log1p(np.quantile(radius,[.25,.5,.75])),
                 np.quantile(xyz[:,2],[.25,.5,.75])]


@torch.inference_mode()
def run(output):
    if output.exists():
        raise FileExistsError(output)
    fit, probe, _ = p.normal_populations()
    training = [(f,r) for f,r in train.normal_fit_groups(fit)[2] if f<210 and f%10 in (3,6)]
    probe = [(f,r) for f,r in probe if f>=219]
    assert len(training)==30 and [f for f,_ in probe]==list(range(219,350,10))
    model = train.load_model(train.DEFAULT_CHECKPOINT)
    host = p.FrozenHost()
    features, targets = [], []
    result = dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT), fit=[f for f,_ in training], held={})
    for records in (training, probe):
        for f,r in records:
            raw = p.read_normal_record(r)
            obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
            sample, enc = model.encode_measurements(obs,train.native_measurements(obs,np.arange(len(obs.ids))))
            ev = {}
            actual = model.score_encoded(sample,enc,evidence=ev)["score"]
            quant = ev["appearance_quantiles"].cpu().numpy()
            y = np.array([quant[1],np.log(quant[2]-quant[0])])
            x = design(obs.xyz)
            if records is training:
                features.append(x); targets.append(y)
                continue
            rows = p.normal_queries(f,raw)
            tail = actual[rows]>=torch.quantile(actual[rows],.99)
            result["held"][f] = {}
            for key, pred in dict(constant=mean,geometry=mean+(x-center)/scale@coef).items():
                mid, spread = pred[0], np.exp(pred[1])
                q = ev["appearance_quantiles"].new_tensor([mid-spread/2,mid,mid+spread/2])
                score = model.score_encoded(sample,enc,appearance_quantiles=q)["score"][rows]
                err = (score-actual[rows]).abs()
                result["held"][f][key] = dict(location_error=float(abs(mid-y[0])),
                    log_width_error=float(abs(pred[1]-y[1])), score_mae=float(err.mean()),
                    tail_mae=float(err[tail].mean()), count=len(rows))
        if records is training:
            X, Y = np.stack(features), np.stack(targets)
            center, scale, mean = X.mean(0), X.std(0).clip(1.e-8), Y.mean(0)
            z = (X-center)/scale
            coef = np.linalg.solve(z.T@z+len(z)*np.eye(z.shape[1]), z.T@(Y-mean))
            result["fit_constants"] = dict(center=center.tolist(),scale=scale.tolist(),mean=mean.tolist(),coef=coef.tolist())
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
