"""Regression checks for the observable evidence and the trained per-template response."""
import unittest

import numpy as np
import torch

import train


class PhysicalCompatibilityTests(unittest.TestCase):
    def test_observed_count_extent_and_vertical_relief(self):
        xyz = np.array([[0.02, 0.05, 0.01], [0.12, 0.05, 0.21], [0.9, 0.05, 0.01]], dtype=np.float32)
        values = train.measured_support(xyz)
        np.testing.assert_allclose(values[:2, :3], [[np.log(3), .05, .10]] * 2, atol=1e-7)
        np.testing.assert_allclose(values[2, :3], [np.log(2), 0, 0], atol=1e-7)
        np.testing.assert_array_equal(values[:, (3, 7)], 0.)
        np.testing.assert_allclose(values[:, 4], np.log(4), atol=1e-7)
        np.testing.assert_allclose(values[:, 5:7], np.tile([np.std(xyz[:, 0]), np.std(xyz[:, 2])], (3, 1)))

    def test_rotating_an_observed_cell_preserves_orthogonal_departure(self):
        offsets = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * [.08, .06, .01]
        rotation, _ = np.linalg.qr(np.random.default_rng(617).normal(size=(3, 3)))
        for points in (offsets, offsets @ rotation):
            values = train.measured_support(points + .16)
            np.testing.assert_allclose(values[:, (3, 7)], .01, atol=1e-7)

    def test_a_missing_return_invalidates_its_cell_even_when_outside_the_eight_neighbors(self):
        from scipy.spatial import cKDTree
        xyz = np.random.default_rng(611).uniform(.01, .29, (64, 3)).astype(np.float32)
        def observations(points):
            empty = torch.empty((len(points), 0))
            return train.p.PointObservations(points, np.arange(len(points)), empty, empty, ())
        full, crop = observations(xyz), observations(xyz[:-1])
        support, tree = train.measured_support(xyz), cKDTree(xyz)
        rows = np.arange(10)
        self.assertTrue(train.complete_observation_support(full, full, support, tree, rows).all())
        self.assertFalse(train.complete_observation_support(crop, full, support, tree, rows).any())

    def test_physical_update_enters_both_inherited_aggregates(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(516)
            verifier = train.TemplateVerifier(context=8, width=12)
        verifier.compatibility = train.PhysicalCompatibility()
        ids = torch.arange(4).expand(2, -1)
        measured = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 8
        inputs = torch.linspace(-.3, .6, steps=42).reshape(2, 21)
        with torch.no_grad():
            verifier.compatibility.profiles[:4, 0] = torch.arange(4)
            inherited = verifier(inputs, ids)
            initial = verifier(inputs, ids, measured=measured, neighborhood=measured.flip(0))
            self.assertTrue(torch.equal(inherited, initial))
            verifier.compatibility.coefficients[0, 1] = -.5
        recorded = []
        result = verifier(inputs, ids, measured=measured, neighborhood=measured.flip(0), record=recorded)
        row = recorded[0]
        expected = -.5 * (measured[:, None, 0] - verifier.compatibility.profiles[ids, 0]).square()
        torch.testing.assert_close(row["logits"], row["base"] - expected)
        aggregate = torch.cat((row["query"], (row["attention"]*row["surprise"]).sum(1, keepdim=True),
                               row["surprise"].mean(1, keepdim=True)), 1)
        torch.testing.assert_close(result, verifier.readout(aggregate).flatten(), atol=0, rtol=0)
        self.assertFalse(torch.equal(result, inherited))
        self.assertTrue(torch.equal(row["correction"], expected))
        prior = torch.logit(row["physical_prior"].double(), eps=1.e-12).float()
        torch.testing.assert_close(row["anchored_logits"], prior - expected, rtol=0, atol=0)
        # The anchored objective trains the same signed correction as the deployment
        # readout, without using the inherited pair-match output as its normal target.
        verifier.zero_grad(set_to_none=True)
        row["anchored_logits"].sum().backward()
        self.assertIsNone(verifier.match[-1].weight.grad)
        self.assertGreater(verifier.compatibility.coefficients.grad.norm().item(), 0)
        with torch.no_grad():
            verifier.compatibility.coefficients[0, 9] = .4
            shifted = verifier(inputs, ids, measured=measured, neighborhood=measured.flip(0))
            aligned = verifier(inputs, ids, measured=measured, neighborhood=measured)
            self.assertFalse(torch.equal(aligned, shifted))
        aligned = verifier(inputs, ids, measured=measured, neighborhood=measured)
        aligned.sum().backward()
        self.assertGreater(verifier.compatibility.coefficients.grad.norm().item(), 0)


@unittest.skipUnless(train.DEFAULT_CHECKPOINT.is_file(), "requires the initialized unified model")
class FullSceneInputsTests(unittest.TestCase):
    @torch.no_grad()
    def test_gathered_inputs_follow_the_same_deployment_graph(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        saved = torch.load(train.DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
        model = train.FunctionPreservingATG(saved["native_width"], saved["classes"], saved["width"]).eval()
        train.restore_unified(model, saved["model"])
        rng = np.random.default_rng(907)
        xyz = rng.normal(size=(180, 3)).astype(np.float32)
        def tensor(width):
            return torch.from_numpy(rng.normal(size=(len(xyz), width)).astype(np.float32))
        obs = train.p.PointObservations(xyz, np.arange(len(xyz)), tensor(model.native_width), tensor(model.classes),
                                        tuple(map(str, range(model.classes))))
        inputs, context, full_features = train.full_compatibility_inputs(model, obs, context=True)
        plain = {}
        score = model.predict(obs, evidence=plain)["score"]
        cached = {}
        replay = model.predict_measurements(obs, inputs, reference_context=context, evidence=cached)["score"]
        self.assertTrue(torch.equal(score, replay))
        self.assertTrue(torch.equal(plain["reference_context"], context))
        self.assertTrue(torch.equal(plain["physical"], cached["physical"]))
        rows = np.arange(0, 80, 5)
        full_ids = model.joint_memory(full_features[rows])[1]
        self.assertTrue(torch.equal(cached["reference_ids"][rows], full_ids))
        future = cached["compatibility"]["measured"][rows].roll(1, 0)
        sample = (0, obs, rows, obs.ids[rows], future, inputs, context, full_ids)
        # Requesting either normal training probability never changes a point score.
        for changed in (False, True):
            if changed:
                model.shortlist.verifier.compatibility.coefficients[0, 1] = .07
            baseline = model.predict(obs)["score"]
            diagnostic = {}
            replay = model.predict_measurements(obs, inputs, evidence=diagnostic, reference_context=context)["score"]
            self.assertTrue(torch.equal(baseline, replay))
            raw, target = train.matched_compatibility(model, sample)
            anchored, next_target = train.matched_compatibility(model, sample, anchored=True)
            self.assertTrue(torch.equal(target, next_target))
            pair = diagnostic["compatibility"]
            self.assertTrue(torch.equal(raw, pair["logits"][rows]))
            self.assertTrue(torch.equal(anchored, pair["anchored_logits"][rows]))
            if not changed:
                self.assertTrue(torch.equal(pair["correction"], torch.zeros_like(pair["correction"])))
                expected = torch.logit(pair["physical_prior"].double(), eps=1.e-12).float()
                self.assertTrue(torch.equal(pair["anchored_logits"], expected))
