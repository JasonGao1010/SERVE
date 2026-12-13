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

    def test_physical_update_enters_both_inherited_aggregates(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(516)
            verifier = train.TemplateVerifier(context=8, width=12)
        verifier.enable_joint_projection(classes=3)
        ids = torch.arange(4).expand(2, -1)
        measured = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 8
        inputs = torch.linspace(-.3, .6, steps=42).reshape(2, 21)
        with torch.no_grad():
            verifier.compatibility.profiles[:4, 0] = torch.arange(4)
            inherited = verifier(inputs, ids)
            initial = verifier(inputs, ids, measured=measured, neighborhood=measured.flip(0))
            self.assertTrue(torch.equal(inherited, initial))
            verifier.output.measured[0, 0, 1] = -.5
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
        self.assertIsNone(verifier.output.learned.weight.grad)
        self.assertGreater(verifier.output.measured.grad.norm().item(), 0)
        with torch.no_grad():
            verifier.output.measured[0, 0, 9] = .4
            shifted = verifier(inputs, ids, measured=measured, neighborhood=measured.flip(0))
            aligned = verifier(inputs, ids, measured=measured, neighborhood=measured)
            self.assertFalse(torch.equal(aligned, shifted))
        aligned = verifier(inputs, ids, measured=measured, neighborhood=measured)
        aligned.sum().backward()
        self.assertGreater(verifier.output.measured.grad.norm().item(), 0)
