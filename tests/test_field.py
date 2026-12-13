"""Independent initialization, information boundaries and score accounting."""

import unittest

import numpy as np
import torch

import train


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(72)
        xyz = rng.normal(size=(80, 3)).astype(np.float32)
        xyz[:, 0] += 10
        x = torch.tensor(rng.normal(size=(80, 5)), dtype=torch.float32)
        logits = torch.tensor(rng.normal(size=(80, 3)), dtype=torch.float32)
        cls.obs = train.p.PointObservations(xyz, np.arange(80) * 3, x, logits, ("a", "b", "c"))
        cls.batch = train.observations(cls.obs, np.arange(80))
        cls.allowed = torch.eye(3, dtype=torch.bool)[torch.arange(80) % 3]
        cls.allowed[::7] = False
        cls.source = np.column_stack((np.zeros(80, int), cls.obs.ids))
        cls.stats = train.normal_statistics(*cls.batch[:3], cls.allowed, cls.source, count=12)
        cls.model = train.SERVE(cls.stats)

    def test_real_source_rows_and_deterministic_initialization(self):
        self.assertEqual(int(self.stats["counts"].sum()), 80)
        self.assertTrue(np.isin(self.stats["sources"][:, 1], self.obs.ids).all())
        torch.manual_seed(901)
        other = train.SERVE(self.stats)
        torch.testing.assert_close(other.state_dict(), self.model.state_dict(), atol=0, rtol=0)

    def test_target_and_repeated_ray_do_not_enter_context(self):
        xyz = np.array([[1.0, 0, 0], [2.0, 0, 0], [3.0, 1, 0], [3.0, -1, 0], [4.0, 0, 1]])
        a, y, _ = train.rays(xyz, np.arange(2))
        xyz[:2] *= 4
        b, z, _ = train.rays(xyz, np.arange(2))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(y, z))
        self.assertFalse(train.rays(xyz[:2], np.arange(2))[2])

    @torch.no_grad()
    def test_prediction_is_exactly_explained(self):
        evidence = {}
        result = self.model.predict(self.obs, evidence=evidence)
        torch.testing.assert_close(result["score"], evidence["components"].sum(1), atol=1e-5, rtol=1e-6)
        torch.testing.assert_close(result["logits"], self.obs.logits, atol=0, rtol=0)
        np.testing.assert_array_equal(result["slots"], self.obs.ids)
        torch.testing.assert_close(evidence["source_frame_slot"], self.model.sources[evidence["template"]])

    def test_joint_identity_matters_with_unchanged_marginals(self):
        prior = torch.tensor([[0.5, 0.5]]).log()
        a = torch.tensor([[0.0, 8.0]])
        matched = train.explain(prior, a, a)[0]
        conflicting = train.explain(prior, a, a.flip(1))[0]
        self.assertGreater(conflicting.item(), matched.item())

    def test_unmapped_points_have_no_class_loss(self):
        terms = self.model.losses(self.batch, torch.zeros_like(self.allowed))
        self.assertEqual(terms["semantic"].item(), 0)
        self.assertTrue(torch.isfinite(sum(terms.values())))
        self.assertGreater(terms["support"].item(), 0)

    def test_no_range_cost_without_neighbor(self):
        a, c, z, _ = self.batch
        prior, _, eg, _ = self.model.energies(a, c, z, False, self.model.dictionary())
        self.assertEqual(int(eg.count_nonzero()), 0)
        torch.testing.assert_close(prior.exp(), self.model.mass.expand_as(prior))

    def test_class_restriction_keeps_unmapped_support_at_equal_weight(self):
        terms = self.model.losses(self.batch, self.allowed)
        prior, ea, eg, _ = self.model.energies(*self.batch, self.model.dictionary())
        permitted = (self.allowed.float() @ self.model.profiles.T) > 0
        permitted[~self.allowed.any(1)] = True
        expected = -(prior - ea - eg).masked_fill(~permitted, -torch.inf).logsumexp(1).mean()
        torch.testing.assert_close(terms["support"] + terms["semantic"], expected)

    def test_detector_checkpoint_cannot_be_used_as_initialization(self):
        with self.assertRaises(ValueError):
            train.restore(dict(kind="function-preserving-atg"), "cpu")

    @torch.no_grad()
    def test_routing_can_overcome_rare_template_odds(self):
        model = train.SERVE(self.stats)
        _, c, _, _ = self.batch
        dictionary = model.dictionary()
        x = (c - model.context_mean) / model.context_scale
        base = model.mass.log() - train.squared_distance(x, model.context) / (2 * x.shape[1])
        q = torch.nn.functional.normalize(model.context_encoder(x))
        before = model.conditional(c, dictionary, True)[0]
        torch.testing.assert_close(before, (base + q @ dictionary[1].T).log_softmax(1), atol=0, rtol=0)
        model.routing.mul_(1000)
        change = model.conditional(c, dictionary, True)[0] - base
        self.assertGreater((change.amax(1) - change.amin(1)).max().item(), 2.0)
