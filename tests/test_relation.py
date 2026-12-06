"""Regressions for the center compatibility gradient and matched relation interventions."""

import unittest

import numpy as np
import torch

from prepare import PointObservations
from train import ComplementaryATG, MetricNeighborhoods, SupportSystem, matched_donor_batches


class RelationTests(unittest.TestCase):
    def test_center_score_gradient_inside_one_fixed_event(self):
        system = SupportSystem(1, 1, 4, 2, modes=5).double()
        with torch.no_grad():
            system.embeddings.zero_()
            system.embeddings[2, :4].copy_(torch.eye(4))
            for project in system.projections:
                project.weight.zero_()
                project.bias.zero_()
            system.rel_radius[1] = -1
        x = torch.zeros(1, 1, dtype=torch.double)
        token = torch.zeros(1, 4, dtype=torch.double)
        joint = torch.tensor([[4., 3., 2., 1.]], dtype=torch.double, requires_grad=True)
        ctx = torch.tensor([[0., 2., -1., 1.]], dtype=torch.double)

        def evaluate(center):
            return system(x, x, x, x, token, token, center, ctx, x[:, 0])

        out = evaluate(joint)
        ids = out["event"][0]
        w = .5 / 4 + .5 * joint[0].div(2).softmax(0)
        ratio = (system.prior[0, ids] @ w).log() - (out["log_ctx"][0, ids].exp() @ w).log()
        torch.testing.assert_close(out["context_ratio"][0], ratio)
        neutral = system(x, x, x, x, token, token, joint, token, x[:, 0])
        torch.testing.assert_close(neutral["context_ratio"], torch.zeros_like(neutral["context_ratio"]))
        self.assertTrue(bool(out["score"] > 0))
        grad, = torch.autograd.grad(out["score"].sum(), joint)
        self.assertGreater(abs(float(grad[0, 0])), 1e-4)
        step = torch.zeros_like(joint)
        step[0, 0] = 1e-4
        plus, minus = evaluate(joint + step), evaluate(joint - step)
        self.assertTrue(torch.equal(ids, plus["event"][0]) and torch.equal(ids, minus["event"][0]))
        torch.testing.assert_close((plus["score"] - minus["score"]) / (2e-4), grad[0, :1])
        system.weighted_event = False
        legacy = evaluate(joint)
        expected = system.prior[0, ids].sum().log() - out["log_ctx"][0, ids].exp().sum().log()
        torch.testing.assert_close(legacy["context_ratio"][0], expected)
        torch.testing.assert_close(legacy["score"], evaluate(joint + step)["score"])

    def test_matching_is_a_scan_level_permutation_and_excludes_unavailable_rows(self):
        rng = np.random.default_rng(18)
        xyz = rng.normal(size=(481, 3)).astype(np.float32)
        slots = 2 * rng.permutation(len(xyz))
        radius = np.linalg.norm(xyz, axis=1)
        bins = np.digitize(radius, [1, 2])
        bins[7] = 3  # singleton
        mask = (np.arange(len(xyz)) % 3).astype(np.uint8)
        def assignment(size):
            result = np.full(len(xyz), -1)
            for rows, perm in matched_donor_batches(slots, xyz, radius, bins, mask, size):
                self.assertLessEqual(len(rows), size)
                result[rows] = rows[perm]
            return result
        donors = assignment(64)
        rows = np.arange(len(xyz))
        np.testing.assert_array_equal(np.sort(donors), rows)
        np.testing.assert_array_equal(assignment(256), donors)
        np.testing.assert_array_equal(bins, bins[donors])
        np.testing.assert_array_equal(mask, mask[donors])
        np.testing.assert_array_equal(rows == donors, (mask == 0) | (rows == 7))

    def test_donor_interventions_hold_query_marginals_gap_and_counterpart_fixed(self):
        torch.manual_seed(9)
        rng = np.random.default_rng(9)
        xyz = rng.normal(size=(96, 3)).astype(np.float32)
        obs = PointObservations(xyz, np.arange(len(xyz)), torch.randn(96, 3), torch.randn(96, 2), ("a", "b"))
        model = ComplementaryATG(3, 2, modes=8).eval()
        model.encoders.fit_appearance(torch.cat((obs.features, obs.logits), 1))
        patches = MetricNeighborhoods(obs)
        batch = patches.measurements(np.arange(12))
        donor = torch.roll(torch.arange(12), shifts=6)
        with torch.no_grad():
            a, g = model.encoders.anchors(patches.measurements(np.arange(12, 96)))
            model.support.enroll(a, g, torch.arange(84) % 2, torch.from_numpy(np.linalg.norm(xyz[12:], axis=1)))
            full = model(batch)
            ref = model(batch, donor_event=donor)
            ctx = model(batch, donor_context=donor)
            for ablated in (ref, ctx):
                torch.testing.assert_close(full["deficits"][:, :3], ablated["deficits"][:, :3], atol=0, rtol=0)
            for name in ("event", "membership"):
                torch.testing.assert_close(ref[name], full[name][donor], atol=0, rtol=0)
                torch.testing.assert_close(ctx[name], full[name], atol=0, rtol=0)
            torch.testing.assert_close(ref["log_ctx"], full["log_ctx"], atol=0, rtol=0)
            self.assertFalse(torch.equal(ctx["log_ctx"], full["log_ctx"]))
            self.assertFalse(torch.equal(full["context_ratio"], ref["context_ratio"]))
            self.assertFalse(torch.equal(full["context_ratio"], ctx["context_ratio"]))
            # Make all rows eligible in one range bin and retain the context
            # dimensions in both scores so the intervention has testable power.
            model.support.range_cuts.zero_()
            model.support.rel_radius[1] = -2
            all_batch = patches.measurements(np.arange(96))
            full = model(all_batch)
            for control in ("full", "marginal", "donor-context", "donor-reference"):
                model.control = control
                pred = model.predict(obs)
                np.testing.assert_array_equal(pred["slots"], obs.ids)
                torch.testing.assert_close(pred["logits"], obs.logits)
                if control == "marginal":
                    torch.testing.assert_close(pred["score"], full["deficits"][:, :2].relu().norm(dim=1))
                elif control == "full":
                    torch.testing.assert_close(pred["score"], full["score"])
                else:
                    self.assertTrue(pred["donor_matched"].all())
                    self.assertFalse(torch.allclose(pred["score"], full["score"]))

        # The center is the first of four shared-attention calls. Differentiate
        # with respect to its output alone to exclude the other three paths.
        calls = []
        hook = model.joint.register_forward_hook(lambda m, args, output: calls.append(output))
        try:
            full = model(batch)
        finally:
            hook.remove()
        center_grad, = torch.autograd.grad(full["score"].sum(), calls[0])
        self.assertTrue(torch.isfinite(center_grad).all())
        self.assertGreater(center_grad.norm().item(), 0.)


if __name__ == "__main__":
    unittest.main()
