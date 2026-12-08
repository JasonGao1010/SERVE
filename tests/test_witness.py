"""Tests for evidence visibility and marginalization in the normal witness study."""
import unittest

import torch

from train import SectorPredictor, WitnessPredictor


class PredictiveLikelihoodTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cumulative_sector_distributions_and_fixed_weight_routing(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(206)
            x, edges = torch.randn(5, 8), torch.randn(5, 16, 7)
            valid = torch.ones(5, 16, dtype=torch.bool)
            valid[0] = False
            base = torch.randn(5, 4)
            for stage in range(6):
                with self.subTest(stage=stage):
                    model = SectorPredictor(stage, 8, 7, 6)
                    lp = model(x, edges, valid, base)
                    torch.testing.assert_close(lp, (base @ model.patterns.T).log_softmax(1))
                    model.readout[-1].weight.normal_()
                    lp = model(x, edges, valid, base)
                    torch.testing.assert_close(lp.logsumexp(1), torch.zeros(5), atol=1.e-6, rtol=0.)
                    swapped = model(x, edges, valid, base, swap=True)
                    torch.testing.assert_close(swapped[0], lp[0], atol=0., rtol=0.)
                    if stage == 5:
                        self.assertGreater((swapped - lp).abs().max().item(), 1.e-6)
                    else:
                        torch.testing.assert_close(swapped, lp, atol=0., rtol=0.)

    @torch.inference_mode()
    def test_masked_joint_and_template_routing(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(206)
            for kind in ("center", "additive", "joint", "template_shared", "template_routed"):
                with self.subTest(kind=kind):
                    model = WitnessPredictor(kind, 2, 3, 8, 7)
                    a, g = torch.rand(1, 2), torch.rand(1, 3)
                    edges, valid = torch.rand(1, 6, 8), torch.tensor([[1, 1, 1, 1, 0, 0]]).bool()
                    patterns = model.patterns
                    inputs = (a.expand(16, -1), g.expand(16, -1), edges.expand(16, -1, -1),
                              valid.expand(16, -1))
                    nll, prob, gate, _, weights = model(*inputs, patterns, torch.ones_like(patterns).bool())
                    joint = (-nll).exp()
                    torch.testing.assert_close(joint.sum(), torch.tensor(1.))
                    torch.testing.assert_close(prob, (joint @ patterns).expand_as(prob))
                    if gate is not None:
                        torch.testing.assert_close(gate, gate[0].expand_as(gate))
                        torch.testing.assert_close(weights, weights[0].expand_as(weights))
                    target, mask = patterns[6:7], torch.tensor([[True, False, True, False]])
                    expected = joint[((patterns == target) | ~mask).all(-1)].sum()
                    output = model(a, g, edges, valid, target, mask)
                    torch.testing.assert_close((-output[0][0]).exp(), expected)
                    if kind.startswith("template"):
                        swapped = model(a, g, edges, valid, target, mask, swap=True)
                        torch.testing.assert_close(swapped[2], output[2])
                        torch.testing.assert_close(swapped[4], output[4].roll(1, dims=1))
                        if kind == "template_shared":
                            torch.testing.assert_close(swapped[0], output[0])

    @torch.inference_mode()
    def test_zero_corrections_preserve_absolute_sector_probabilities(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(208)
            a, g = torch.randn(2, 2), torch.randn(2, 3)
            edges, valid = torch.randn(2, 6, 8), torch.ones(2, 6, dtype=torch.bool)
            valid[1] = False
            y = torch.tensor([[1., 0., 0., 1.], [0., 1., 1., 0.]])
            mask = torch.tensor([[True, False, True, True], [False, True, True, False]])
            reference = torch.tensor([[.12, .82, .56, .30], [.80, .13, .04, .67]])
            expected = -torch.where(y.bool(), reference.log(), (-reference).log1p())
            for kind in ("joint", "template_shared", "template_routed"):
                with self.subTest(kind=kind):
                    model = WitnessPredictor(kind, 2, 3, 8, 7)
                    model.zero_residual()
                    nll, prob = model(a, g, edges, valid, y, mask, base_logits=reference.logit())[:2]
                    torch.testing.assert_close(prob, reference)
                    torch.testing.assert_close(nll, (expected * mask).sum(1))
