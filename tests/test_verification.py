"""Regression tests for shared measured geometry, MMD and temporal correspondence."""
import unittest
import numpy as np
import torch

import prepare as p
import train


class VerificationObservationsTests(unittest.TestCase):
    def test_shared_tree_and_metric(self):
        rng = np.random.default_rng(2)
        xyz = rng.uniform(-.32, .32, (48, 3)).astype(np.float32)
        torch.manual_seed(6)
        obs = p.PointObservations(xyz, np.arange(len(xyz)), torch.randn(len(xyz), 2),
                                  torch.randn(len(xyz), 2), ('f', 'g'))
        bank = train.VerificationPatches(obs, frame=8)
        rows = np.array([13, 4, 9, 13, 1])
        data = bank.measurements(rows)
        model = train.VerificationGeometry(8)
        output = model(data)
        single = model(bank.measurements(rows[:1]))
        torch.testing.assert_close(output[0], single[0])
        torch.testing.assert_close(output[0], output[3])
        output.sum().backward()
        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()))
        self.assertTrue(torch.equal(train.physical_targets(data, data), torch.zeros(len(rows))))
        other = {**data, 'physical': data['physical'].roll(1, 0)}
        self.assertTrue((train.physical_targets(data, other)>=0).all())
        torch.testing.assert_close(train.physical_targets(data, other),train.physical_targets(other, data))
        masked = {**data, 'physical':torch.zeros_like(data['physical'])}
        self.assertTrue(torch.isnan(train.physical_targets(data,masked)).all())
        live = train.VerificationPatches(obs).measurements(rows)
        self.assertTrue((live['region_id']<0).all())
        self.assertTrue((data['region_id']>=0).all())

    def test_repeats_require_three_stable_scans(self):
        frame = np.repeat(np.arange(3), 3)
        world = np.tile(np.array([[0.,0,0],[1,0,0],[2,0,0]]), (3,1))
        data = dict(frame=frame, world=world, normal_world=np.tile([0.,0.,1.], (9,1)),
                    surface_valid=np.ones(9, dtype=bool))
        data['world'][[4,7],2] = [.1, .2]
        labels=np.array([-1,0,1,-1,0,1,-1,0,2])
        pairs=train.verification_repeats(data,labels)
        np.testing.assert_array_equal(pairs,[[0,3],[3,6]])
        self.assertEqual(train.verification_repeats({**data, 'frame':frame*2},labels).shape,(0,2))


class NormalVerificationTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(min(threads, 2))
        self.addCleanup(torch.set_num_threads, threads)
        rng = np.random.default_rng(811)
        xyz = rng.normal(size=(88, 3)).astype(np.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.obs = p.PointObservations(xyz, 2 * np.arange(len(xyz)), torch.randn(88, 5),
                                           torch.randn(88, 4), ("a", "b", "c", "d"))
            self.model = train.NormalVerification(5, 4, modes=8, width=8).eval()
        patches = train.VerificationPatches(self.obs, frame=0)
        raw = {k: v.numpy() for k, v in patches.measurements(np.arange(88)).items()}
        self.enroll = {k: v[:48] for k, v in raw.items()}
        scale = {k: v[48:68] for k, v in raw.items()}
        y = np.resize(np.array([-1, 0, 2]), 88)
        self.model.fit_native(self.enroll)
        self.model.freeze_geometry()
        self.report = self.model.enroll(self.enroll, y[:48], scale, y[48:68], "cpu")
        self.batch = train.normal_batch(raw, slice(68, 88), "cpu")

    @torch.no_grad()
    def test_actual_references_exact_minima_and_deployment(self):
        m = self.model
        selected = self.report["template_rows"]
        self.assertEqual(len(set(selected)), len(selected))
        np.testing.assert_array_equal(m.ref_native.numpy(), self.enroll["native"][selected])
        m.gamma.zero_()
        out = m(self.batch, typed=True)
        da, dg, _, _ = m._raw_distances(self.batch, m._bank())
        a, g = torch.log1p(da / m.units_sq[0]), torch.log1p(dg / m.units_sq[1])
        independent = a.amin(1) + g.amin(1)
        joint = out["center"].amin(1)
        torch.testing.assert_close(out["score"], torch.lerp(independent, joint, m.lambda_value()))
        self.assertTrue((joint >= independent - 1e-6).all())
        self.assertEqual(out["class_valid"].tolist(), [True, False, True, False])
        for k in (0, 2):
            member = m.reference_label == k
            marginal = a[:, member].amin(1) + g[:, m.geometry_class[:, k]].amin(1)
            expected = torch.lerp(marginal, out["center"][:, member].amin(1), m.lambda_value())
            torch.testing.assert_close(out["class_score"][:, k], expected)
            self.assertTrue((expected >= out["score"] - 1e-6).all())
        restored = train.NormalVerification(5, 4, modes=8, width=8).eval()
        restored.load_state_dict(m.state_dict(), strict=True)
        pred = restored.predict(self.obs)
        torch.testing.assert_close(pred["score"], m.predict(self.obs)["score"], rtol=0, atol=0)
        torch.testing.assert_close(pred["logits"], self.obs.logits, rtol=0, atol=0)
        torch.testing.assert_close(pred["semantic"], self.obs.logits.argmax(1))
        np.testing.assert_array_equal(pred["slots"], self.obs.ids)

    def test_frozen_identity_live_reference_and_blind_context_gradients(self):
        m, b = self.model, self.batch
        m.gamma.fill_(.75)
        target = m.targets(b)
        ctx = m._context_logits(b)
        torch.testing.assert_close(ctx, m._context_logits({**b, "native": b["native"].flip(0),
                                  "semantic": b["semantic"].flip(0), "physical": b["physical"].flip(0)}))
        out = m(b, typed=True)
        out["class_score"][:, out["class_valid"]].sum().backward()
        self.assertTrue(torch.isfinite(m.fusion_logit.grad))
        self.assertGreater(m.template_identity.grad.abs().max().item(), 0.)
        self.assertTrue(all(v.grad is None for v in m.context.parameters()))
        torch.nn.functional.cross_entropy(out["context_logits"], target).backward()
        self.assertTrue(any(v.grad.abs().max() > 0 for v in m.context.parameters() if v.grad is not None))
        with torch.no_grad():
            before = m._bank()[0][3].clone()
            next(m.geometry.parameters())[0].add_(1)
            self.assertFalse(torch.equal(m._bank()[0][3], before))
            self.assertTrue(torch.equal(m.targets(b), target))
