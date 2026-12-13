"""Scientific invariants for independent conditional normal learning."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


import train
import nuscenes_data as nu


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(5)
        xyz = rng.normal(size=(67, 3)).astype("f")
        xyz[:, 0] += 10
        feat = torch.from_numpy(rng.normal(size=(67, 5)).astype("f"))
        logits = torch.from_numpy(rng.normal(size=(67, 3)).astype("f"))
        cls.obs = train.p.PointObservations(
            xyz, np.arange(len(xyz)) * 2, feat, logits, ("a", "b", "c")
        )
        cls.model = train.SERVE(5, 3, width=32, depth=2).eval()
        cls.batch = train.observations(cls.obs, np.arange(len(xyz)))

    def test_hidden_direction_and_partition(self):
        xyz = np.array(
            [
                [1.0, 0, 0],
                [2.0, 0, 0],
                [3.0, 1, 0],
                [4.0, -1, 0],
                [5.0, 1, 1],
                [5.0, 1, -1],
            ]
        )
        axis, regions, target = train.angular_context(xyz, [0, 1], "cpu")
        xyz[:2] *= 8
        b, r, t = train.angular_context(xyz, [0, 1], "cpu")
        torch.testing.assert_close(axis, b, atol=0, rtol=0)
        torch.testing.assert_close(regions, r, atol=0, rtol=0)
        self.assertFalse(torch.equal(t, target))
        self.assertTrue((regions[:, :, 5] > 0).all())
        # Changing any other ray must affect one and only one sibling.
        for i in range(2, 6):
            modified = xyz.copy()
            modified[i] *= 2
            _, c, _ = train.angular_context(modified, [0, 1], "cpu")
            self.assertEqual(int((c[0, :, 3] != regions[0, :, 3]).sum()), 1)
        self.assertTrue(
            torch.isfinite(
                self.model.template(*train.angular_context(xyz[:2], [0], "cpu")[:2])[0]
            ).all()
        )

    @torch.no_grad()
    def test_moments_match_direct_regression_and_network_starts_at_zero(self):
        rng = np.random.default_rng(21)
        x = torch.tensor(rng.normal(size=(450, 21)), dtype=torch.double)
        y = torch.tensor(rng.normal(size=(450, 9)), dtype=torch.double)
        labels = torch.eye(3, dtype=torch.bool)[torch.arange(len(x)) % 3]
        gram = train.moments(x, y, labels)
        fit = train.normal_equations(gram, 3, 9)
        z = (x - fit["x_origin"]) / fit["x_unit"]
        standardized = (y - fit["origin"]) / fit["unit"]
        design = torch.cat((z, labels.double()), 1)
        direct = torch.linalg.lstsq(design, standardized).solution
        torch.testing.assert_close(
            direct,
            torch.cat((fit["regression"], fit["offset"])),
            atol=1e-10,
            rtol=1e-10,
        )
        model = train.SERVE(5, 3, width=32, depth=2)
        model.install(gram)
        a, c, _ = self.batch
        loc, scale, prior = model.template(a, c)
        basis = (train.predictors(a, c) - model.x_origin) / model.x_unit
        torch.testing.assert_close(
            loc, (basis @ model.regression)[:, None, :] + model.offset, atol=0, rtol=0
        )
        torch.testing.assert_close(scale, torch.ones_like(scale), atol=0, rtol=0)
        torch.testing.assert_close(prior.exp(), torch.full_like(prior, 1 / 3))

    def test_mirrored_network_has_live_gradients_without_a_step(self):
        m = train.SERVE(**self.model.config)
        allowed = torch.eye(3, dtype=torch.bool)[torch.arange(67) % 3]
        sum(m(self.batch, allowed)).backward()
        for a, b in zip(m.plus.parameters(), m.minus.parameters()):
            self.assertTrue(torch.isfinite(a.grad).all())
            self.assertGreater(a.grad.norm(), 0.0)
            torch.testing.assert_close(a.grad, -b.grad)

    @torch.no_grad()
    def test_predictive_support_and_mixture_likelihood(self):
        from scipy.stats import multivariate_normal, norm
        from scipy.special import logsumexp

        m = train.SERVE(**self.model.config).double()
        m.offset.copy_(torch.arange(27).reshape(3, 9) / 20)
        m.logit_chol[1, 0] = 0.6
        m.slope.fill_(0.15)
        batch = tuple(x[:1].double() for x in self.batch)
        y = batch[2][0].numpy()
        allowed = torch.tensor([[False, True, True]])
        nll, ce = m(batch, allowed)
        logq, full = [], []
        cov = (m.logit_chol @ m.logit_chol.T).numpy()
        for k, mu in enumerate(m.offset.numpy()):
            loc = mu[1:] + (y[0] - mu[0]) * m.slope.numpy()
            logq.append(
                norm.logpdf(y[0], mu[0])
                + multivariate_normal.logpdf(y[1:-3], loc[:-3])
                - np.log(3)
            )
            full.append(logq[-1] + multivariate_normal.logpdf(y[-3:], loc[-3:], cov))
        self.assertAlmostEqual(nll.item(), -logsumexp(full), places=9)
        self.assertAlmostEqual((nll + ce).item(), -logsumexp(full[1:]), places=9)
        q = np.exp(logq - logsumexp(logq))
        # Integrate over all possible one-observation posterior distributions.
        predictive = sum(q[i] * (np.ones(3) + np.eye(3)[i]) / 4 for i in range(3))
        expected = np.mean(y[-3:]) - np.log(predictive @ np.exp(y[-3:]))
        self.assertAlmostEqual(m(batch).item(), expected, places=9)

    @torch.no_grad()
    def test_template_excludes_center_and_tail_excludes_logits_from_routing(self):
        batch = tuple(x.clone() for x in self.batch)
        before = self.model(batch, explain=True)
        batch[2][:, -1] += 3
        after = self.model(batch, explain=True)
        for key in ("expected_log_range", "normal_weights", "expected_appearance"):
            torch.testing.assert_close(before[key], after[key])
        self.assertFalse(torch.equal(before["score"], after["score"]))

    @torch.no_grad()
    def test_neutral_reference_and_offset_invariance(self):
        b = tuple(x.clone() for x in self.batch)
        reference = self.model(b)
        b[2][:, -3:] += 2
        torch.testing.assert_close(self.model(b), reference, atol=1e-6, rtol=1e-6)
        b[2][:, -3:] = 7
        torch.testing.assert_close(
            self.model(b), torch.zeros_like(reference), atol=1e-10, rtol=0
        )

    def test_unmapped(self):
        allowed = torch.zeros(67, 3, dtype=torch.bool)
        _, ce = self.model(self.batch, allowed)
        self.assertAlmostEqual(ce.item(), 0, places=6)

    def test_complete_block_coverage(self):
        indices = torch.arange(38117)
        chunks = list(train.blocks((indices, indices + 2)))
        torch.testing.assert_close(torch.cat([a for a, b in chunks]), indices)
        torch.testing.assert_close(torch.cat([b for a, b in chunks]), indices + 2)

    @torch.no_grad()
    def test_save_and_native_output(self):
        torch.manual_seed(901)
        other = train.SERVE(**self.model.config)
        torch.testing.assert_close(
            other.state_dict(), self.model.state_dict(), atol=0, rtol=0
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.pt"
            train.save(path, other, "initial", steps=0)
            loaded = train.restore(torch.load(path, weights_only=True), "cpu")
            evidence = {}
            result = loaded.predict(self.obs, evidence=evidence)
            torch.testing.assert_close(evidence["point_score"], self.model(self.batch))
            torch.testing.assert_close(result["score"], evidence["components"].sum(1))
            torch.testing.assert_close(
                result["score"],
                (
                    evidence["neighbor_weights"]
                    * evidence["point_score"][evidence["neighbor_rows"]]
                ).sum(1),
            )
            np.testing.assert_array_equal(result["slots"], self.obs.ids)
            self.assertTrue(torch.equal(result["logits"], self.obs.logits))
            self.assertTrue(torch.equal(result["semantic"], self.obs.logits.argmax(1)))
        with self.assertRaises(ValueError):
            train.restore(dict(kind="conditional-templates"), "cpu")

    def test_registered_static_visibility_and_labels(self):
        points = np.array(
            [[5, 0, 0, 1], [4, 2, 0, 1], [5, -2, 1, 1], [6, 3, 2, 1]], dtype="f"
        )
        pose = np.eye(4)
        pose[0, 3] = 1
        first = nu.Frame(points, np.array([1, 1, 2, 1]), np.arange(4), np.eye(4))
        other = nu.Frame(
            points - [1, 0, 0, 0], np.array([1, 2, 2, 1]), np.arange(3), pose
        )
        rows, registered = nu.registered(first, other, np.array([False, True, False]))
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(registered, points[:, :3])
        self.assertNotIn("movable_object.debris", nu.CLASSES)
        self.assertNotIn("movable_object.trafficcone", nu.CLASSES)

    def test_source_replay_preserves_full_target_pass(self):
        pre = train.epoch_order(0, 28130, 207, 0)
        np.testing.assert_array_equal(np.sort(pre), np.arange(28130))
        used = []
        for epoch in range(3):
            order = train.epoch_order(315, 28130, 207, epoch)
            np.testing.assert_array_equal(
                order, train.epoch_order(315, 28130, 207, epoch)
            )
            np.testing.assert_array_equal(np.sort(order[order < 315]), np.arange(315))
            np.testing.assert_array_equal(
                np.flatnonzero(order >= 315), np.arange(4, 393, 5)
            )
            used.extend(order[order >= 315])
        self.assertEqual(len(set(used)), 234)

    def test_unique_rider_and_coarse_category(self):
        mapping = np.zeros((15, 19), bool)
        mapping[14, [1, 6]] = True
        frame = nu.Frame(
            np.array([[0, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]]),
            np.full(3, 14),
            np.arange(3),
            np.eye(4),
        )
        rider = (14, (6,), np.eye(4), np.array([4.0, 2.0, 2.0]))
        pose = np.eye(4)
        pose[0, 3] = 1
        unresolved = (14, (), pose, np.array([1.0, 1.0, 1.0]))
        scan = nu.Scan(
            Path("scan"), Path("label"), np.eye(3), np.eye(4), (rider, unresolved)
        )
        out = nu.semantic_targets(scan, frame, mapping)
        np.testing.assert_array_equal(
            out[:, [1, 6]], [[False, True], [True, True], [True, True]]
        )

    def test_matching_uses_original_slots_with_holes(self):
        pitch = np.linspace(0.4, -0.4, 128)
        slots = np.arange(128) * 1024 + np.arange(128)
        cloud = np.stack((np.cos(pitch), np.zeros(128), np.sin(pitch), np.ones(128)), 1)
        sample = dict(slots=slots, slot_count=128 * 1024, xyzi=cloud)
        retained = train.matched_rows(
            sample, np.array([-0.6, pitch[87], pitch[19], 0.7])
        )
        np.testing.assert_array_equal(retained, [19, 87])
        np.testing.assert_array_equal(slots[retained] // 1024, [19, 87])
