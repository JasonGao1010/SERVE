"""Replay compact native enrollment and audit retrieval from the serialized zero-update field."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from template_enrollment import train, p


@torch.inference_mode()
def run(checkpoint):
    model = train.load_model(checkpoint)
    control = train.load_model(p.ROOT/"assets/runs/medoid-enrollment/initial.pt")
    fit, probe, _ = p.normal_populations()
    frames = train.normal_fit_groups(fit)[0]
    host = p.FrozenHost()
    collected = []
    for index in np.linspace(0, len(frames)-1, 8, dtype=int):
        frame, record = frames[index]
        raw = p.read_normal_record(record)
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rows = p.normal_queries(frame, raw)
        x, patch, _ = train.native_measurements(obs, rows)
        _, _, g, _, _ = train.native_components(control, x, patch)
        g[::64] = train.native_components(control, x[::64], patch[::64])[2]
        collected.append((obs.features[rows], g, train.measured_support(obs.xyz)[rows], raw["allowed"][rows]))
    features, geometry = (torch.cat(column) for column in list(zip(*collected))[:2])
    physical, allowed = (np.concatenate(column).astype(float) for column in list(zip(*collected))[2:])
    assert features.shape == (32768, 72)
    unit = F.normalize(features.double().cpu(), dim=1)
    _, _, axes = torch.linalg.svd(unit, full_matrices=False)
    weight = model.embedding.weight.double().cpu()
    torch.testing.assert_close(weight @ weight.T, torch.eye(48,dtype=weight.dtype), atol=1.e-7, rtol=0)
    torch.testing.assert_close(weight.T @ weight, axes[:48].T @ axes[:48], atol=1.e-7, rtol=0)
    appearance = F.normalize(model.embedding(features), dim=1)
    joint = model.joint_features(appearance, geometry)
    coords = joint.double().cpu().numpy()
    chosen, _ = train.enrollment_medoids(coords, np.arange(0, len(coords), 64))
    means, prior = train.enrollment_profiles(coords, physical, allowed, chosen, True)
    verifier = model.shortlist.verifier
    for actual, expected in ((model.appearance_memory.bank, F.normalize(appearance[chosen])),
                             (model.geometry_memory.bank, F.normalize(geometry[chosen])),
                             (model.joint_memory.bank, joint[chosen]), (verifier.tokens, joint[chosen]),
                             (verifier.compatibility.profiles, means), (verifier.relation.classes, prior)):
        np.testing.assert_allclose(actual.cpu(), torch.as_tensor(expected).cpu(), atol=2.e-6, rtol=0)
    for frame in (219,319):
        raw = p.read_normal_record(dict(fit+probe)[frame])
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        inputs = train.native_measurements(obs, np.arange(len(obs.ids)))
        _, enc = model.encode_measurements(obs, inputs)
        a = F.normalize(obs.features @ model.embedding.weight.T, dim=1)
        torch.testing.assert_close(enc["appearance"], a, atol=2.e-6, rtol=0)
        torch.testing.assert_close(enc["alternate_appearance"], a, atol=2.e-6, rtol=0)
        assert not enc["view_variance"].any()
        bank = model.appearance_memory
        a, b = enc["appearance"][::128], enc["alternate_appearance"][::128]
        radii, ids = model.marginal(a, bank, b)
        q, delta = train.NativeR3.appearance_coordinates(a, b, bank)
        d2 = (q[:,None]-bank.bank.cpu()).square().sum(2)+delta.square().sum(1)[:,None]
        expected = d2.argsort(dim=1, stable=True)[:,:ids.shape[1]]
        torch.testing.assert_close(ids, expected)
        torch.testing.assert_close(radii, d2.gather(1,expected)[:,-1].sqrt())
        pred = model.predict_measurements(obs, inputs)
        np.testing.assert_array_equal(pred["slots"],obs.ids)
        assert torch.equal(pred["logits"], obs.logits) and pred["score"].isfinite().all()
        print(frame, len(obs.ids), len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    run(parser.parse_args().checkpoint)
