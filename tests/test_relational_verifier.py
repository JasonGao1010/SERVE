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

    def test_missing_source_and_peer_enrollment_mask_separate_targets(self):
        # Includes an unregistered class (1), an unlabelled peer (-1) and an
        # unverified correspondence. Physical prediction and routing have
        # independent gradients even when neither class can be supervised.
        source = torch.tensor([1, 0, 1, 0, 0])
        peer = torch.tensor([0, 1, -1, 0, 1])
        verified = torch.tensor([True, True, True, True, False])
        masks = train.supervision_masks(source, peer, verified, torch.tensor([True, False]))
        absolute, category, joint = [torch.ones(5, requires_grad=True) for _ in range(3)]
        shifts = torch.zeros(5, 2, requires_grad=True)
        routes = torch.zeros(5, 2, requires_grad=True)
        measured = torch.tensor([0.2, 0.9]).expand_as(shifts)
        physical_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            -shifts, measured, reduction="none").mean(1)
        physical_nll = -(routes.softmax(1) * measured).sum(1).log()
        train.relation_loss(absolute, category, joint, physical_bce + physical_nll, masks).backward()
        self.assertEqual(absolute.grad.ne(0).tolist(), [False, True, False, True, True])
        self.assertTrue(torch.equal(absolute.grad, category.grad))
        self.assertEqual(joint.grad.ne(0).tolist(), [True, False, False, True, False])
        for v in (shifts, routes):
            self.assertEqual(v.grad.ne(0).any(1).tolist(), [True, True, True, False, False])

    def test_response_spaces_and_both_routing_distributions(self):
        from copy import deepcopy

        self.verifier.enable_joint_projection(2)
        self.verifier.relation.classes[:4] = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.6, 0.4]])
        def state(v):
            record = []
            v(self.x, self.ids, measured=self.b, neighborhood=self.h, host_prob=self.appearance, record=record)
            r = record[0]
            return r["surprise"], r["attention"], r["relation_mass"] / r["relation_mass"].sum(1, keepdim=True)

        original = state(self.verifier)
        for mode in train.RESPONSE_MODES[1:]:
            with self.subTest(mode=mode), torch.no_grad():
                v = deepcopy(self.verifier)
                v.constrain_response(mode)
                for actual, initial in zip(state(v), original):
                    torch.testing.assert_close(actual, initial, rtol=0, atol=0)
                v.relation.modulation[0, :] = 0.4
                v.relation.confidence.fill_(0.5)
                v.output.learned.weight.mul_(1.5)
                scores, alpha, mass = state(v)
                delta = scores - original[0]
                centered = delta - delta.mean(1, keepdim=True)
                if mode == "common":
                    self.assertLess(centered.abs().max().item(), 1e-6)
                elif mode == "routing":
                    self.assertTrue(torch.equal(scores, original[0]))
                else:
                    self.assertLess(delta.mean(1).abs().max().item(), 1e-6)
                for route, old in zip((alpha, mass), original[1:]):
                    self.assertEqual(torch.equal(route, old), mode in ("common", "contrast"))
                # Even with learned confidence, a pure response shift cannot
                # change either weight distribution.
                v.output.learned.bias[0] += 2
                _, other_alpha, other_mass = state(v)
                self.assertTrue(torch.equal(alpha, other_alpha))
                self.assertTrue(torch.equal(mass, other_mass))

    def test_intrinsic_migrates_trained_contrast_and_keeps_only_estimable_directions(self):
        from copy import deepcopy

        v = self.verifier
        v.enable_joint_projection(2)
        with torch.no_grad():
            # A nonzero fixed physical routing row exercises general checkpoint
            # migration; the measured production anchor has a zero routing row.
            v.output.measured[1, 1, 4] = .3
            v.constrain_response("contrast")
            v.relation.modulation[:, :-1].uniform_(-.3, .3, generator=self.rng)
            v.output.learned.weight[0].mul_(1.2)
            v.output.learned.bias[0].add_(.023)
            v.output.measured[0, 0, 0] = -.17
        def scores(model):
            q, k = model.relation_inputs(self.x, self.ids)
            return model.pair_state(self.x, self.ids, q, k, measured=self.b,
                                    neighborhood=self.h, host_prob=self.appearance)

        intrinsic = deepcopy(v)
        intrinsic.use_centered_utility()
        trained = dict(intrinsic.output.named_parameters()) | dict(intrinsic.relation.named_parameters())
        self.assertEqual({k: p.numel() for k, p in trained.items()},
                         dict(measured=50, weight=12, modulation=7 * 12))
        for expected, actual in zip(scores(v), scores(intrinsic)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        s, a, _ = scores(intrinsic)
        ((s * a).sum() + s.square().mean()).backward()
        for p in trained.values():
            self.assertGreater(p.grad.abs().sum().item(), 0)
        with torch.no_grad():
            for p in trained.values():
                p.add_(.025 * p.grad)
        new_scores, new_route, _ = scores(intrinsic)
        torch.testing.assert_close(a, new_route, atol=0, rtol=0)
        torch.testing.assert_close(s.mean(1), new_scores.mean(1), atol=1e-6, rtol=0)
        self.assertGreater((s - new_scores).abs().max().item(), 0)

    def test_host_free_forward_and_relations_retain_raw_response_and_route(self):
        from copy import deepcopy

        old = self.verifier
        old.enable_joint_projection(2)
        old.constrain_response("contrast")
        with torch.no_grad():
            old.output.learned.weight[0].add_(.13)
            old.output.measured[0, 1].add_(.21)
        for separate_route in (False, True):
            if separate_route:
                with torch.no_grad():
                    old.output.learned.weight[1].add_(.22)
                    old.output.learned.bias[1].sub_(.19)
                    old.output.measured[1, 2].sub_(.27)
            new = deepcopy(old)
            new.use_centered_utility()
            self.assertEqual(hasattr(new.output, "raw_route"), separate_route)
            for inputs in ({}, dict(measured=self.b, neighborhood=self.h)):
                with self.subTest(separate_route=separate_route, physical=bool(inputs)):
                    a = old.relations(self.x, self.ids, **inputs)
                    b = new.relations(self.x, self.ids, **inputs)
                    for original, migrated in zip(a, b):
                        torch.testing.assert_close(original, migrated, atol=0, rtol=0)
                    torch.testing.assert_close(old(self.x, self.ids, **inputs),
                                               new(self.x, self.ids, **inputs), atol=0, rtol=0)

    def test_trained_full_routing_migration_refuses_before_mutation(self):
        v = self.verifier
        v.enable_joint_projection(2)
        with torch.no_grad():
            v.relation.confidence.fill_(.07)
        with self.assertRaisesRegex(ValueError, "Learned full response"):
            v.use_centered_utility()
        self.assertEqual(v.response_mode, "full")
        self.assertFalse(hasattr(v.output, "anchor_weight"))
