"""Check migration of the pooled field's learned primitives on tied and sparse evidence."""
import unittest

import numpy as np
import torch

import train


class FieldTests(unittest.TestCase):
    def test_metric_residual_is_in_bank_units(self):
        memory = train.JointMemory()
        with torch.no_grad():
            memory.scale.fill_(.005)
            memory.transform.mul_(8.)
        feature = torch.zeros(2,128)
        displacement = torch.ones_like(feature,requires_grad=True)
        result = memory.coordinates(feature,displacement)
        torch.testing.assert_close(result,displacement.double())
        result.sum().backward()
        torch.testing.assert_close(displacement.grad,torch.ones_like(displacement))

    def test_order_state_inherits_mixed_pool_and_preserves_constant_after_updates(self):
        model = train.FunctionPreservingATG(8,3)
        with torch.no_grad():
            model.neighborhood[0].mean_shift.fill_(.2)
            model.extension_readout.order_mix[0].fill_(.3)
            model.extension_readout.order_logits[0].copy_(torch.linspace(-1,1,9))
        pool = train.RankAttention()
        pool.inherit(model)
        x = torch.tensor([0.,1.,2.,2.,4.,5.,5.,7.,8.],dtype=torch.float64)
        neighbors = np.array([[j for j in range(9) if j!=i] for i in range(9)])
        valid = np.arange(8)[None,:] < np.arange(9)[:,None]
        for j in range(2):
            expected = model.neighborhood[j](x,neighbors,valid,maximum=bool(j),order_weights=model.extension_readout.order(j))
            torch.testing.assert_close(pool(j,x,neighbors,valid),expected)
        with torch.no_grad():
            pool.weights.add_(torch.linspace(-1,1,9))
        torch.testing.assert_close(pool(0,torch.ones_like(x),neighbors,valid),torch.ones_like(x))

    def test_dense_interaction_preserves_diagonal_readout_and_unlocks_cross_terms(self):
        base = train.MarginalReadout()
        x = torch.arange(15,dtype=torch.float32).reshape(5,3)/10
        z = torch.nn.functional.pad(x,(2,1))
        expected = x + base.output(base.features(z)).diagonal(dim1=1,dim2=2)[:,:3]
        model = train.EvidenceInteraction(base)
        actual = model(x)
        torch.testing.assert_close(actual,expected)
        actual[:,0].sum().backward()
        self.assertGreater(model.input.weight.grad[:model.hidden_width,1:].abs().sum().item(),0)


@unittest.skipUnless(train.PARENT.is_file(), "requires the local research parent")
class ParentTests(unittest.TestCase):
    def test_parent_matches_paired_evidence_and_teacher(self):
        import json

        path = train.PARENT
        report = path.parent.with_name(path.parent.name + "-dev") / "result.json"
        result = json.loads(report.read_text())
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(train.p.digest(path), result["checkpoint"])
        self.assertEqual(train.p.digest(train.p.ROOT / saved["field_teacher"]), saved["field_teacher_digest"])
        model = train.load_model(path, device="cpu")
        self.assertEqual(sum(p.numel() for p in model.parameters()), result["parameters"])
        torch.testing.assert_close(model.state_dict(), saved["model"], rtol=0, atol=0)

    def test_expansion_is_seed_independent_and_preserves_scores(self):
        parent = train.load_model(train.PARENT, device="cpu")
        model = train.migrate(train.load_model(train.PARENT, init_seed=711, device="cpu"))
        other = train.migrate(train.load_model(train.PARENT, init_seed=913, device="cpu"))
        torch.testing.assert_close(model.state_dict(), other.state_dict(), rtol=0, atol=0)
        rng = np.random.default_rng(402)
        xyz = rng.normal(size=(97, 3)).astype(np.float32)
        xyz[:, 0] += 8
        obs = train.p.PointObservations(
            xyz,
            np.arange(len(xyz)) * 3,
            torch.randn(len(xyz), model.native_width),
            torch.randn(len(xyz), model.classes),
            tuple(map(str, range(model.classes))),
        )
        before, after = {}, {}
        with torch.inference_mode():
            expected = parent.predict(obs, evidence=before)
            actual = model.predict(obs, evidence=after)
            for k in ("score", "semantic", "logits"):
                self.assertTrue(torch.equal(expected[k], actual[k]))
            np.testing.assert_array_equal(expected["slots"], actual["slots"])
            self.assertTrue(torch.equal(before["reference_ids"], after["reference_ids"]))
            self.assertTrue(after["explanation"]["costs"].isfinite().all())
            # An isolated intervention on this in-memory copy must change
            # deployed scores through joint evidence alone, with IDs fixed.
            model.explanation.support.weight[0, 0] = 1
            changed = {}
            result = model.predict(obs, evidence=changed)
            self.assertTrue(torch.equal(changed["reference_ids"], after["reference_ids"]))
            self.assertFalse(torch.equal(result["score"], actual["score"]))
            self.assertTrue(torch.equal(result["logits"], actual["logits"]))


class ExplanationTests(unittest.TestCase):
    def test_target_and_repeated_ray_do_not_enter_context(self):
        xyz = np.array([[1.0, 0, 0], [2.0, 0, 0], [3.0, 1, 0], [3.0, -1, 0], [4.0, 0, 1]])
        context, observed, available = train.angular_context(xyz)
        self.assertTrue(available)
        xyz[:2] *= 4
        changed, target, _ = train.angular_context(xyz)
        np.testing.assert_array_equal(context[:2], changed[:2])
        self.assertFalse(np.array_equal(observed[:2], target[:2]))
        self.assertFalse(train.angular_context(xyz[:2])[2])

    def test_peak_order_uses_one_eligible_teacher_peak_per_component(self):
        groups = np.array([0, 0, 0, 1, 1])
        inside = np.array([False, True, True, True, True])
        teacher = torch.tensor([9.0, 2.0, 1.0, 1.0, 0.0])
        student = torch.tensor([-1.0, 2.0, 8.0, 1.0, 4.0], requires_grad=True)
        self.assertEqual(train.peak_loss(groups, inside, student, teacher).item(), 0.0)
        swapped = student.flip(0)
        self.assertGreater(train.peak_loss(groups, inside, swapped, teacher).item(), 0.0)
