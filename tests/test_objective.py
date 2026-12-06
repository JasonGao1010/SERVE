"""Check measured training gradients against hand-computed objective directions."""

import unittest

import torch
from torch import nn

from train import OBJECTIVE_NAMES, ObjectiveStep, SupportSystem, objective_weights


class ObjectiveTests(unittest.TestCase):
    def test_conflicts_and_actual_update_leave_optimizer_untouched(self):
        model = nn.Linear(2, 1, bias=False, dtype=torch.float64)
        reference = nn.Linear(2, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1., 2.]]))
        reference.load_state_dict(model.state_dict())
        vectors = model.weight.new_tensor([[3, 4], [-3, -4], [4, -3], [0, 0], [1, 0]])
        weights = objective_weights([2., .5, 1., 1., 0.])
        for active in (model, reference):
            optimizer = torch.optim.AdamW(active.parameters(), lr=.01)
            terms = dict(zip(OBJECTIVE_NAMES, (vectors @ active.weight[0]).unbind()))
            if active is model:
                observation = ObjectiveStep(model, terms)
                self.assertIsNone(model.weight.grad)
                before = model.weight.detach().clone()
            sum(weights[k] * v for k, v in terms.items()).backward()
            optimizer.step()
        torch.testing.assert_close(model.weight, reference.weight, atol=0, rtol=0)
        result = observation.report(weights)["all"]
        self.assertAlmostEqual(result["gradient_norm"]["disc"], 5.)
        self.assertAlmostEqual(result["weighted_gradient_norm"]["disc"], 10.)
        self.assertAlmostEqual(result["gradient_cosine"]["disc/cover"], -1.)
        self.assertAlmostEqual(result["gradient_cosine"]["disc/rel"], 0.)
        self.assertIsNone(result["gradient_cosine"]["disc/support"])
        descent = (before - model.weight.detach()).flatten()
        self.assertAlmostEqual(result["update_norm"], float(descent.norm()))
        self.assertAlmostEqual(result["descent_cosine"]["disc"], float(vectors[0] @ descent / (5 * descent.norm())))

    def test_real_objective_combines_declared_weights_and_observed_relations(self):
        torch.manual_seed(13)
        model = SupportSystem(2, 2, 4, 2, modes=8)
        model.enroll(torch.randn(32, 2), torch.randn(32, 2), torch.arange(32) % 2, torch.rand(32))
        a0, g0 = torch.randn(2, 4, 2)
        ha, hg = torch.randn(2, 4, 2)
        tokens = torch.randn(4, 4, 4)
        valid = torch.tensor([True, False, True, False])
        out = model(a0, g0, ha, hg, *tokens, torch.rand(4), ctx_valid=valid)
        labels = torch.tensor([0, 0, 1, -1])
        default = model.objective(out, labels)
        torch.testing.assert_close(default["loss"], sum(default[name] for name in OBJECTIVE_NAMES))
        weights = objective_weights((0., .5, 2., .1, 3.))
        terms = model.objective(out, labels, weights=weights)
        torch.testing.assert_close(terms["loss"], sum(weights[name] * terms[name] for name in OBJECTIVE_NAMES))
        torch.testing.assert_close(terms["rel"], terms["rel_a_to_g"] + terms["rel_g_to_a"] + terms["rel_context"])
        self.assertEqual(terms["context_points"].item(), 2)
        self.assertEqual(terms["disc_points"].item(), 3)
        with self.assertRaises(ValueError):
            objective_weights([0.] * 5)
        with self.assertRaises(ValueError):
            objective_weights([.1, float("nan"), 1., 0., 0.])


if __name__ == "__main__":
    unittest.main()
