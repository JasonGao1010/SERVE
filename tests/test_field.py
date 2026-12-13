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
        cls.model = train.SERVE(5, 3, 3, width=32, depth=2).eval()
        cls.batch = train.observations(cls.obs, np.arange(len(xyz)))
        cls.labels = torch.eye(3, dtype=torch.bool)[torch.arange(len(xyz)) % 3]
        gram = train.moments(*cls.batch, cls.labels)
        cls.model.install(gram, cls.batch[1][:3])

    def test_physical_surface_and_absolute_support(self):
        xyz = self.obs.xyz.copy()
        xyz[:, 2] = 0
        planar = train.p.PointObservations(
            xyz, self.obs.ids, self.obs.features, self.obs.logits, self.obs.vocabulary
        )
        context, _, _ = train.observations(planar, np.arange(len(xyz)))
        self.assertTrue((context[:, 4] == 0).all())
        self.assertTrue((self.batch[0][:, 4] > 0).all())
        decreased = train.p.PointObservations(
            self.obs.xyz,
            self.obs.ids,
            self.obs.features,
            self.obs.logits - 3,
            self.obs.vocabulary,
        )
        other = train.observations(decreased, np.arange(len(xyz)))
        self.assertTrue((self.model(other) > self.model(self.batch)).all())

    def test_cdf_likelihood_and_complement(self):
        from scipy.special import expit

        x, marks, logits = self.batch
        with torch.no_grad():
            prior, loc, width = self.model.template(x)
            threshold = marks.roll(1, 0)
            level = threshold.numpy() @ self.model.axis.numpy()
            cdf = expit(
                (level[:, None] - loc[:, :, 0].numpy()) / width[:, :, 0].numpy()
            )
            event = marks.numpy() @ self.model.axis.numpy() <= level
            self.assertTrue(event.any() and not event.all())
            mass = prior.exp().numpy() * np.where(event[:, None], cdf, 1 - cdf)
            score = self.model(self.batch, threshold=threshold)
            np.testing.assert_allclose(
                score.exp().reciprocal(), (prior.exp().numpy() * cdf).sum(1), atol=1e-12
            )
            nll, sem = self.model(self.batch, self.labels, threshold=threshold)
            self.assertAlmostEqual(nll.item(), -np.log(mass.sum(1)).sum(), places=9)
            self.assertAlmostEqual(
                (nll + sem).item(), -np.log(mass[self.labels.numpy()]).sum(), places=9
            )
            _, missing = self.model(
                self.batch, torch.zeros_like(self.labels), threshold=threshold
            )
            self.assertAlmostEqual(missing.item(), 0, places=9)

    def test_all_explanations_can_fail_without_a_score_cap(self):
        x, marks, logits = self.batch
        base = self.model(self.batch)
        for i in range(marks.shape[1]):
            bad = marks.clone()
            bad[:, i] -= 100 * self.model.log_scale.exp().max() / self.model.axis[i]
            self.assertTrue((self.model((x, bad, logits)) > base + np.log(2)).all())
        extreme = marks + 1e4
        extreme[:, 0] = -1e4
        loss = self.model(self.batch, self.labels, threshold=extreme)
        self.assertTrue(torch.isfinite(sum(loss)))
        self.assertTrue(
            torch.isfinite(
                sum(self.model(self.batch, self.labels, threshold=marks + 1e4))
            )
        )

    def test_analytic_fit_and_deterministic_residual(self):
        x, marks, _ = self.batch
        prior, mean, width = self.model.template(x)
        direct = torch.stack([marks[valid].mean(0) for valid in self.labels.T])
        axis = torch.linalg.svd(marks - marks.mean(0), full_matrices=False).Vh[0].abs()
        torch.testing.assert_close(self.model.axis, axis)
        expected = (direct @ axis)[:, None].expand_as(mean)
        torch.testing.assert_close(mean, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(
            prior.exp().sum(1), torch.ones(len(x), dtype=torch.double)
        )
        self.assertTrue((width > 0).all())
        for a, b in zip(self.model.plus.parameters(), self.model.minus.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_both_losses_and_deployed_score_have_live_gradients(self):
        m = self.model
        objectives = [
            sum(m(self.batch, self.labels, threshold=self.batch[1].roll(1, 0))),
            m(self.batch).sum(),
        ]
        for objective in objectives:
            grads = torch.autograd.grad(objective, tuple(m.parameters()))
            # The outer context starts neutral but its weights receive
            # gradients from both the deployed score and the fitted objective.
            gate_grad = dict(zip(dict(m.named_parameters()), grads))["gate.weight"]
            self.assertGreater(gate_grad[:, 5:].norm(), 0)
            for g in grads:
                self.assertTrue(g.isfinite().all() and g.abs().max() > 0)
        x, marks, logits = self.batch
        x = x.detach().requires_grad_()
        grad = torch.autograd.grad(m((x, marks, logits)).sum(), x)[0]
        self.assertGreater(grad[:, :4].norm(), 0)
        self.assertGreater(grad[:, 4].norm(), 0)
        torch.testing.assert_close(
            grad[:, 5:], torch.zeros_like(grad[:, 5:]), rtol=0, atol=0
        )

    def test_outer_context_excludes_the_query(self):
        rows = np.array([0])
        altered = self.obs.features.clone()
        altered[0] += 100
        other = train.p.PointObservations(
            self.obs.xyz, self.obs.ids, altered, self.obs.logits, self.obs.vocabulary
        )
        before = train.observations(self.obs, rows)
        after = train.observations(other, rows)
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_complete_block_coverage(self):
        indices = torch.arange(38117)
        chunks = list(train.blocks((indices, indices + 2)))
        torch.testing.assert_close(torch.cat([a for a, b in chunks]), indices)
        torch.testing.assert_close(torch.cat([b for a, b in chunks]), indices + 2)

    @torch.no_grad()
    def test_save_and_native_output(self):
        torch.manual_seed(901)
        other = train.SERVE(**self.model.config)
        other.install(train.moments(*self.batch, self.labels), self.batch[1][:3])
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
            torch.testing.assert_close(result["score"], self.model(self.batch))
            torch.testing.assert_close(result["score"], evidence["components"].sum(1))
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
