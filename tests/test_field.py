"""Scientific invariants for independent conditional normal learning."""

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
            with self.assertRaises(ValueError):
                train.restore(
                    dict(torch.load(path, weights_only=True), stage="mixed"), "cpu"
                )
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

    def test_stu_epoch_excludes_probe_and_calibration(self):
        fit, probe, calibration = train.p.normal_populations()
        self.assertEqual((len(fit), len(probe)), (315, 35))
        order = train.epoch_order(len(fit), 207, 0)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(fit)))
        np.testing.assert_array_equal(order, train.epoch_order(len(fit), 207, 0))
        scans = {fit[i][1]["scan_sha256"] for i in order}
        self.assertTrue(scans.isdisjoint(r["scan_sha256"] for _, r in probe))
        self.assertTrue(scans.isdisjoint(r["scan_sha256"] for r in calibration))
