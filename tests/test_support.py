"""Regression checks for template identity, event leakage and marginal/readout semantics."""

import unittest

import numpy as np
import torch

from prepare import PointObservations
from train import AnchoredMetric, ComplementaryATG, MetricNeighborhoods, SupportSystem


class SupportTests(unittest.TestCase):
    def test_radius_belongs_to_its_mode_and_the_anchor_survives(self):
        metric = AnchoredMetric(1, 2)
        with torch.no_grad():
            metric.anchors[:, 0] = torch.tensor([1., 3.])
            metric.radius[:] = torch.tensor([0., 4.])
            metric.spread[:] = torch.tensor([1., 2.])
        x = torch.zeros(1, 1)
        distance, excess, base = metric(x, x)
        torch.testing.assert_close(distance, base)
        self.assertEqual(distance.argmin(1).item(), 0)
        self.assertEqual(excess.argmin(1).item(), 1)
        self.assertEqual(excess.min().item(), -.5)
        with torch.no_grad():
            metric.offset.copy_(-metric.anchors)
        distance, _, _ = metric(x, x)
        torch.testing.assert_close(distance, base / 2**.5)

    def test_same_joint_cost_can_have_different_relaxations(self):
        system = SupportSystem(1, 1, 4, 2, modes=2)
        with torch.no_grad():
            system.edges = torch.tensor([[0, 1], [0, 1]])
        x = torch.zeros(2, 1)
        tokens = torch.zeros(2, 4)
        vals = system.marginals(x, x, x, x)
        vals.update(za=torch.tensor([[.2, .8], [.6, 1.]]), zg=torch.tensor([[.9, .3], [.5, 1.]]))
        out = system(x, x, x, x, tokens, tokens, tokens, tokens, x[:, 0], marginals=vals)
        torch.testing.assert_close(out["gap"], torch.tensor([.6, 0.]))
        torch.testing.assert_close(out["gap"] + out["deficits"][:, :2].sum(1), torch.full((2,), 1.1))
        torch.testing.assert_close(out["score"], torch.tensor([.7, .61**.5]))

    def test_center_intervention_leaves_the_blind_event_predictor_unchanged(self):
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        xyz = rng.normal(size=(128, 3)).astype(np.float32)
        obs = PointObservations(xyz, np.arange(len(xyz)) * 2, torch.randn(128, 3),
                                torch.randn(128, 2), ("a", "b"))
        model = ComplementaryATG(3, 2, modes=8).eval()
        model.encoders.fit_appearance(torch.cat((obs.features, obs.logits), dim=1))
        with torch.no_grad():
            torch.nn.init.normal_(model.encoders.a_residual.weight, std=.01)
            torch.nn.init.normal_(model.encoders.g_residual.weight, std=.01)
        rows = np.array([4])
        before = MetricNeighborhoods(obs).measurements(rows)
        obs.features[rows] += 100
        obs.logits[rows] -= 100
        after = MetricNeighborhoods(obs).measurements(rows)
        self.assertTrue(before["context_valid"].any())
        self.assertFalse(torch.equal(before["native"], after["native"]))
        with torch.no_grad():
            out = model(before)
            changed = model(after)
            torch.testing.assert_close(out["log_ctx"], changed["log_ctx"], atol=0, rtol=0)
            torch.testing.assert_close(out["zg"], changed["zg"], atol=0, rtol=0)
            self.assertFalse(torch.equal(out["za"], changed["za"]))
            torch.testing.assert_close(out["log_a"], changed["log_a"], atol=0, rtol=0)
            self.assertFalse(torch.equal(out["log_g"], changed["log_g"]))
            # Intervening on center remission and the central physical patches
            # changes the physical observation but cannot provide the context target.
            after = dict(before, physical=before["physical"].clone(), center=before["center"] + 1)
            after["physical"][..., 3] += 1
            changed = model(after)
            torch.testing.assert_close(out["log_ctx"], changed["log_ctx"], atol=0, rtol=0)
            torch.testing.assert_close(out["za"], changed["za"], atol=0, rtol=0)
            self.assertFalse(torch.equal(out["zg"], changed["zg"]))
            torch.testing.assert_close(out["log_g"], changed["log_g"], atol=0, rtol=0)
            self.assertFalse(torch.equal(out["log_a"], changed["log_a"]))
            surrounding = dict(before, semantic=before["semantic"] + 1)
            self.assertFalse(torch.equal(out["log_ctx"], model(surrounding)["log_ctx"]))


if __name__ == "__main__":
    unittest.main()
