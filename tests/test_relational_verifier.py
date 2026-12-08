"""Migration and evidence checks for the unified template outcome and its measure."""

import unittest

import torch

import train


class ReferenceProjectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(176)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(507)
            self.verifier = train.TemplateVerifier(6, width=12)
        self.x = torch.randn((8, 19), generator=self.rng)
        self.x[:, :6] = torch.tensor([0.8, 0.2, 0.5, 0.55, 0.45, 1.0])
        self.ids = torch.arange(4).expand(8, -1)
        self.b = torch.randn((8, 8), generator=self.rng)
        self.h = torch.randn((8, 8), generator=self.rng)
        self.appearance = torch.tensor([[0.9, 0.1]]).expand(8, -1)

    def test_migration_and_independent_routing_block(self):
        v = self.verifier
        before = v(self.x, self.ids)
        v.enable_joint_projection(2)
        record = []
        after = v(
            self.x, self.ids, measured=self.b, neighborhood=self.h, host_prob=self.appearance, record=record
        )
        torch.testing.assert_close(after, before, atol=0, rtol=0)
        with torch.no_grad():
            v.output.measured[1, 1, 1] = 0.5
        changed = []
        v(self.x, self.ids, measured=self.b, neighborhood=self.h, host_prob=self.appearance, record=changed)
        torch.testing.assert_close(changed[0]["surprise"], record[0]["surprise"], atol=0, rtol=0)
        self.assertFalse(torch.equal(changed[0]["attention"], record[0]["attention"]))

    def test_conditional_templates_change_both_aggregates_and_learn(self):
        v = self.verifier
        v.enable_joint_projection(2)
        v.relation.classes[:4] = torch.tensor([[0.9, 0.1], [0.3, 0.7], [0.8, 0.2], [0.5, 0.5]])
        with torch.no_grad():
            v.relation.modulation[0, 0] = 0.6
            v.relation.modulation[0, -1] = 0.5
        q, k = v.relation_inputs(self.x, self.ids)

        def scores(a):
            return v.pair_state(self.x, self.ids, q, k, measured=self.b, neighborhood=self.h, host_prob=a)

        u, w, average = scores(self.appearance)
        other, other_w, _ = scores(self.appearance.flip(1))
        self.assertFalse(torch.equal(u, other))
        self.assertFalse(torch.equal(w, other_w))
        self.assertFalse(torch.equal(average, u.mean(1, keepdim=True)))
        ((u * w).sum() + average.sum()).backward()
        for tensor in (v.output.learned.weight, v.output.measured, v.relation.modulation):
            self.assertGreater(float(tensor.grad.norm()), 0.0)

    def test_large_negative_match_logits_still_pool_a_finite_set(self):
        v = self.verifier
        v.enable_joint_projection(2)
        with torch.no_grad():
            v.relation.confidence.fill_(-2)
            v.relation.location.fill_(-1000)
            _, _, avg = v.pair_state(
                self.x,
                self.ids,
                *v.relation_inputs(self.x, self.ids),
                measured=self.b,
                neighborhood=self.h,
                host_prob=self.appearance,
            )
        self.assertTrue(torch.isfinite(avg).all())

    def test_unobserved_template_retains_smoothed_population(self):
        counts = torch.tensor([[8, 0], [0, 0]])
        profiles = train.enrolled_class_profiles(counts, torch.tensor([7, 1]))
        torch.testing.assert_close(profiles[1], torch.tensor([7.5, 1.5]) / 9)
        self.assertGreater(profiles[0, 0], profiles[1, 0])
        torch.testing.assert_close(profiles.sum(1), torch.ones(2))
