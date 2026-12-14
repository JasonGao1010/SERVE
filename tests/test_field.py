"""Mechanism, eligibility and identity invariants of normal-variation scoring."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import train


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(5)
        xyz = rng.normal(size=(67, 3)).astype("f")
        xyz[:, 0] += 10
        cls.obs = train.p.PointObservations(
            xyz,
            np.arange(len(xyz)) * 2,
            torch.from_numpy(rng.normal(size=(67, 5)).astype("f")),
            torch.from_numpy(rng.normal(size=(67, 3)).astype("f")),
            ("a", "b", "c"),
        )
        cls.x, _ = train.observations(cls.obs)
        cls.model = train.SERVE(5, 3, 6)
        with torch.no_grad():
            cls.model.bank.copy_(cls.x[:12].reshape(6, 2, -1))
            cls.model.labels.copy_(torch.tensor([0, 1, 2, -1, 1, 0]))
            cls.model.edge.fill_(0.01)
            cls.model.reliability.fill_(0.02)

    def test_shared_position_and_reversal(self):
        # Marginal segments are identical after reversal. The true association
        # explains the point at u=1/4, the reversed pair cannot.
        t = torch.tensor([[[0.0], [1.0]]])
        x = torch.tensor([[0.25]])
        w = torch.ones(1, 1)

        def cost(mode):
            return train.segment_cost([x, x], [t, t], [w, w], mode)

        shared, u = cost("shared")
        self.assertEqual(float(shared), 0)
        self.assertEqual(float(u), 0.25)
        self.assertEqual(float(cost("reversed")[0]), 0.125)
        self.assertEqual(float(cost("static")[0]), 0.125)
        self.assertEqual(float(cost("independent")[0]), 0)

    def test_matrix_expansion_matches_direct_finite_segments(self):
        v = self.x[:18].double()
        t = self.x[20:32].double().reshape(6, 2, -1)
        t[0, 1] = t[0, 0]
        score, u = train.segment_cost([v], [t], [torch.ones(18, 6)], "shared")
        a, b = t.unbind(1)
        truth = train.projection(a, v[:, None], b)
        expected = (v[:, None] - a.lerp(b, truth[:, :, None])).square().mean(2)
        torch.testing.assert_close(u, truth, rtol=0, atol=1.0e-12)
        torch.testing.assert_close(score, expected, rtol=0, atol=1.0e-12)

    def test_normal_mistake_and_unmapped_target(self):
        # The host winner has no role in defining a normal target.
        cost = torch.tensor([[4.0, 2.0, 5.0, 1.0, 2.0, 3.0]] * 3)
        allowed = torch.ones_like(cost, dtype=torch.bool)
        allowed[2, [0, 5]] = False
        pos, neg, best = self.model.support(cost, torch.tensor([0, -1, 0]), allowed)
        torch.testing.assert_close(pos, torch.tensor([3.0, 1.0, 1.0]))
        torch.testing.assert_close(neg, torch.tensor([2.0, torch.inf, torch.inf]))
        torch.testing.assert_close(best, torch.ones(3))

    def test_truth_does_not_enter_observations_or_change_geometry(self):
        obs = self.obs
        x, edges = train.observations(
            obs, dict(allowed=np.ones((67, 3), bool), instance=np.arange(67))
        )
        torch.testing.assert_close(x, self.x, rtol=0, atol=0)
        self.assertEqual(int(edges[:, :, 0].sum()), 0)
        other = train.p.PointObservations(
            obs.xyz, obs.ids, obs.features + 1, obs.logits.flip(1), obs.vocabulary
        )
        y, _ = train.observations(other)
        self.assertTrue(torch.equal(train.parts(x, 5, 3)[1], train.parts(y, 5, 3)[1]))
        self.assertFalse(torch.equal(self.model(x), self.model(y)))

    def test_can_reject_all_explanations_and_attribute_scores(self):
        m = self.model
        x = self.x.clone()
        base = m(x)
        for sl in (slice(0, 8), slice(8, 28), slice(28, 38)):
            changed = x.clone()
            changed[:, sl] += 1000
            self.assertTrue((m(changed) > base).all())
        diagnostics = {}
        torch.testing.assert_close(m(x, controls=diagnostics), base, atol=0, rtol=0)
        for mode in train.MODES:
            control = train.SERVE(5, 3, 6, mode=mode)
            control.load_state_dict(m.state_dict())
            if mode != m.mode:
                torch.testing.assert_close(
                    diagnostics[mode], control(x), atol=0, rtol=0
                )
            if mode in ("independent", "separate_position"):
                self.assertTrue(torch.isfinite(control(x)).all())
                continue
            data = control(x, explain=True)
            torch.testing.assert_close(
                data["score"], data["components"].sum(1), rtol=0, atol=1e-12
            )

    def test_both_losses_and_readout_reach_every_parameter_group(self):
        m = self.model
        n = len(self.x)
        y = torch.arange(n) % 3
        edge = torch.ones(n, 2, 2)
        loss = m.losses(self.x, y, edge, torch.ones(6, dtype=torch.bool)).sum()
        for value in (loss, m(self.x).sum()):
            for g in torch.autograd.grad(value, tuple(m.parameters())):
                self.assertTrue(g.isfinite().all() and g.abs().max() > 0)
        self.assertEqual(
            train.score_gradients(m, self.x)["tensors"], len(list(m.parameters()))
        )

    @torch.no_grad()
    def test_save_and_native_output(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "initial.pt"
            train.save(path, self.model, "initial", steps=0, external=[])
            payload = torch.load(path, weights_only=True)
            loaded = train.restore(payload, "cpu")
            evidence = {}
            result = loaded.predict(self.obs, evidence=evidence)
            torch.testing.assert_close(
                result["score"], self.model(self.x), rtol=0, atol=0
            )
            np.testing.assert_array_equal(result["slots"], self.obs.ids)
            self.assertTrue(torch.equal(result["logits"], self.obs.logits))
            self.assertTrue(torch.equal(result["semantic"], self.obs.logits.argmax(1)))
            with self.assertRaises(ValueError):
                train.restore(dict(payload, steps=1), "cpu")
            with self.assertRaises(ValueError):
                train.restore(dict(payload, kind="shared-support"), "cpu")

    def test_source_exclusion(self):
        m = train.SERVE(5, 3, 3)
        m.sources[:, :, 0] = torch.tensor([206, 206, 30])[:, None]
        m.sources[:, :, 1] = torch.tensor([[5, 7], [30, 32], [5, 7]])
        torch.testing.assert_close(
            m.permitted(206, 17), torch.tensor([False, True, True])
        )

    def test_instance_exclusion_requires_sequence_class_and_nonzero_id(self):
        sources = torch.tensor([[[206, 1, 2, 4]], [[30, 1, 2, 4]], [[206, 1, 2, 0]]])
        labels = torch.tensor([5, 5, 5])
        ids = torch.tensor([4, 4, 0, 4])
        truth = torch.tensor([5, 5, 5, 0])
        sequences = torch.tensor([206, 30, 206, 206])[:, None]
        excluded = train.same_instance(sources, labels, sequences, truth, ids)
        self.assertEqual(excluded.nonzero().tolist(), [[0, 0], [1, 1]])
        self.assertTrue(
            torch.equal(
                excluded[0], train.same_instance(sources, labels, 206, truth, ids)[0]
            )
        )

    def test_stu_epoch_excludes_probe_and_calibration(self):
        fit, probe, calibration = train.p.normal_populations()
        self.assertEqual((len(fit), len(probe)), (315, 35))
        order = train.epoch_order(len(fit), 207, 0)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(fit)))
        np.testing.assert_array_equal(order, train.epoch_order(len(fit), 207, 0))
        scans = {fit[i][1]["scan_sha256"] for i in order}
        self.assertTrue(scans.isdisjoint(r["scan_sha256"] for _, r in probe))
        self.assertTrue(scans.isdisjoint(r["scan_sha256"] for r in calibration))
