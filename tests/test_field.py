"""Check normal supervision and the full-scan OOD readout."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import train


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(5)
        xyz = rng.normal(scale=0.25, size=(67, 3)).astype("f")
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

    def test_normal_risk_includes_every_point_and_emphasizes_the_tail(self):
        # The top 0.1% of 1,001 returns contains two points, even on a short scan.
        scores = (
            torch.linspace(-4, 2, 1001, dtype=torch.double).roll(21).requires_grad_()
        )
        boundary = torch.tensor(0.5, dtype=scores.dtype)
        mean, tail = train.normal_risk(scores, boundary)
        values = torch.nn.functional.softplus(scores - boundary)
        torch.testing.assert_close(mean, values.mean())
        torch.testing.assert_close(tail, values.sort().values[-2:].mean())
        (grad,) = torch.autograd.grad(mean + tail, scores)
        weights = torch.full_like(scores, 1 / len(scores))
        weights[scores.topk(2).indices] += 0.5
        torch.testing.assert_close(grad, weights * (scores - boundary).sigmoid())
        self.assertTrue((grad > 0).all())

    def test_roundoff_in_shape_trace_is_not_an_independent_predictor(self):
        cov = torch.eye(20, dtype=torch.double)
        trace = torch.zeros(10, dtype=torch.double)
        trace[[3, 6, 8]] = 1 / np.sqrt(3)
        cov[10:, 10:] -= (1 - 1e-13) * torch.outer(trace, trace)
        cov[10:, 0] = cov[0, 10:] = trace * 1e-9
        cov[11, 1] = cov[1, 11] = 0.5
        weight = train.shape_regression(cov, torch.float32)
        self.assertLess(float((trace @ weight).norm()), 1e-12)
        self.assertAlmostEqual(float(weight[1, 1]), 0.5)

    def test_auxiliary_gradient_preserves_direct_score_direction(self):
        direct = torch.tensor([2.0, 0.0])
        for aux, expected in (([-3.0, 1.0], [2.0, 1.0]), ([3.0, 1.0], [5.0, 1.0])):
            self.assertEqual(
                train.combine_gradients(direct, torch.tensor(aux)).tolist(), expected
            )
        self.assertTrue(
            torch.equal(
                train.combine_gradients(torch.zeros_like(direct), direct), direct
            )
        )

    def test_class_ranking_skips_unsupported_rows_and_detaches_rival(self):
        # A wrong class can still explain a normal point. The class loss
        # should improve the true match without penalizing the rival score.
        own = torch.tensor([4.0, 1.0, torch.inf, 0.0], requires_grad=True)
        rival = torch.tensor([1.0, 2.0, torch.inf, 1.0], requires_grad=True)
        valid = torch.tensor([True, True, False, False])
        loss = train.ranking_loss(own, rival, valid)
        torch.testing.assert_close(
            loss, train.ranking_loss(own[:2], rival[:2], valid[:2])
        )
        a, b = torch.autograd.grad(loss, (own, rival), allow_unused=True)
        self.assertTrue((a[:2] > 0).all())
        self.assertTrue((a[2:] == 0).all())
        self.assertTrue(b is None or (b == 0).all())
        empty = train.ranking_loss(own, rival, torch.zeros_like(valid))
        self.assertEqual(float(empty.detach()), 0.0)

    def test_truth_is_separate_and_physical_features_are_semantic_free(self):
        allowed = np.zeros((len(self.x), 3), bool)
        allowed[:, 0] = True
        raw = dict(allowed=allowed, instance=np.arange(1, len(self.x) + 1))
        x, edges = train.observations(self.obs, raw)
        torch.testing.assert_close(x, self.x, rtol=0, atol=0)
        self.assertEqual(int(edges[:, :, 0].sum()), 0)
        other = replace(
            self.obs, features=self.obs.features + 1, logits=self.obs.logits.flip(1)
        )
        y, _ = train.observations(other)
        self.assertTrue(torch.equal(train.parts(x, 5, 3)[1], train.parts(y, 5, 3)[1]))
        self.assertFalse(torch.equal(train.parts(x, 5, 3)[0], train.parts(y, 5, 3)[0]))

    def test_full_scan_readout_gradients(self):
        score = self.model.predict(self.obs)["score"]
        weights = torch.linspace(1, 2, len(score), dtype=score.dtype)
        params = dict(self.model.named_parameters())
        grads = torch.autograd.grad((score * weights).mean(), tuple(params.values()))
        for name, grad in zip(params, grads):
            self.assertTrue(grad.isfinite().all(), name)
            self.assertTrue(grad.abs().max() > 0, name)

    def test_joint_witness_cannot_mix_two_different_endpoints(self):
        # Template zero is a perfect match on each marginal separately.
        # Only template one explains both modalities at the same endpoint.
        a = torch.tensor(
            [[[0.0], [9.0]], [[1.0], [2.0]], [[3.0], [4.0]], [[5.0], [6.0]]]
        )
        g = a.clone()
        g[0] = a[0].flip(0)
        x = torch.zeros(1, 1)
        ia, ig, joint, pair = train.SERVE.retrieve(
            x,
            x,
            (a, g),
            None,
            torch.tensor([0.5, 0.5]),
            torch.tensor([0, 1, -1, 2]),
            torch.tensor([0]),
        )
        self.assertEqual(ia.item(), 6)
        self.assertEqual(ig.item(), 1)
        self.assertEqual(joint[0, 0].item(), 2)
        self.assertEqual(pair[0].tolist(), [[0, 2]])
        self.assertTrue(pair[1].item())

    def test_spatial_seed_includes_self_and_respects_metric_radii(self):
        x = torch.tensor([1.0, 3.0, 9.0, 12.0], dtype=torch.double)
        ids = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        dist = torch.tensor(
            [[0.25, 1.0, 1.5], [0.25, 0.75, 1.25], [1.0, 0.75, 0.5], [1.5, 1.25, 0.5]]
        )
        median = self.model.pool(x, ids, dist, 0)
        maximum = self.model.pool(median, ids, dist, 1)
        self.assertEqual(median.tolist(), [3.0, 3.0, 6.0, 10.5])
        self.assertEqual(maximum.tolist(), [3.0, 3.0, 6.0, 10.5])
        self.assertEqual(
            self.model.pool(x, ids, dist, 1).tolist(), [3.0, 3.0, 9.0, 12.0]
        )

    @torch.no_grad()
    def test_save_and_native_output(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "initial.pt"
            train.save(path, self.model, "initial", steps=0, external=[])
            payload = torch.load(path, weights_only=True)
            loaded = train.restore(payload, "cpu")
            evidence, controls = {}, {}
            result = loaded.predict(self.obs, evidence=evidence, controls=controls)
            scores = result["score"]
            torch.testing.assert_close(
                scores, self.model.predict(self.obs)["score"], rtol=0, atol=0
            )
            torch.testing.assert_close(scores, evidence["components"].sum(1))
            np.testing.assert_array_equal(result["slots"], self.obs.ids)
            self.assertTrue(torch.equal(result["logits"], self.obs.logits))
            self.assertTrue(torch.equal(result["semantic"], self.obs.logits.argmax(1)))
            for name in (
                "appearance",
                "geometry",
                "no_spatial",
                "no_region",
                "no_verifier",
                "no_ambiguity",
                "no_radius",
                "no_geometry",
            ):
                self.assertEqual(controls[name].shape, scores.shape, name)
                self.assertTrue(controls[name].isfinite().all(), name)
            with self.assertRaises(ValueError):
                train.restore(dict(payload, steps=1), "cpu")
            with self.assertRaises(ValueError):
                train.restore(dict(payload, kind="normal-variation"), "cpu")

    def test_source_exclusion(self):
        m = train.SERVE(5, 3, 4)
        m.sources[:, :, 0] = torch.tensor([206, 206, 30, 206])[:, None]
        m.sources[:, :, 1] = torch.tensor([[5, 7], [30, 32], [5, 7], [27, 29]])
        torch.testing.assert_close(
            m.permitted(206, 17), torch.tensor([False, True, True, False])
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
