"""Scientific invariants for independent conditional normal learning."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.stats import multivariate_t

import train
import nuscenes_data as nu


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(5)
        xyz = rng.normal(size=(67, 3)).astype("f")
        xyz[:, 0] += 10
        feat = torch.from_numpy(rng.normal(size=(67, 5)).astype("f"))
        logits = torch.from_numpy(rng.normal(size=(67, 3)).astype("f"))
        cls.obs = train.p.PointObservations(
            xyz, np.arange(len(xyz)) * 2, feat, logits, ("a", "b", "c")
        )
        cls.model = train.SERVE(5, 3, width=32, depth=2).eval()
        cls.batch = train.observations(cls.obs, np.arange(len(xyz)))

    def test_hidden_direction_and_partition(self):
        xyz = np.array(
            [
                [1.0, 0, 0],
                [2.0, 0, 0],
                [3.0, 1, 0],
                [4.0, -1, 0],
                [5.0, 1, 1],
                [5.0, 1, -1],
            ]
        )
        axis, regions, target = train.angular_context(xyz, [0, 1], "cpu")
        xyz[:2] *= 8
        b, r, t = train.angular_context(xyz, [0, 1], "cpu")
        torch.testing.assert_close(axis, b, atol=0, rtol=0)
        torch.testing.assert_close(regions, r, atol=0, rtol=0)
        self.assertFalse(torch.equal(t, target))
        self.assertTrue((regions[:, :, 5] > 0).all())
        # Changing any other ray must affect one and only one sibling.
        for i in range(2, 6):
            modified = xyz.copy()
            modified[i] *= 2
            _, c, _ = train.angular_context(modified, [0, 1], "cpu")
            self.assertEqual(int((c[0, :, 3] != regions[0, :, 3]).sum()), 1)
        self.assertTrue(
            torch.isfinite(
                self.model.template(*train.angular_context(xyz[:2], [0], "cpu")[:2])[0]
            ).all()
        )

    @torch.no_grad()
    def test_exact_joint_density_and_accounting(self):
        # Compare the independent closed form in original observation coordinates.
        model = train.SERVE(5, 3, width=32, depth=2).double()
        model.coupling.copy_(torch.linspace(-0.1, 0.1, len(model.coupling)))
        batch = tuple(t.double() for t in self.batch)
        loc, s, b, h = model.template(*batch[:2])
        evidence = model(batch, explain=True)
        for i in (0, 33, 66):
            transform = np.eye(9)
            transform[1:, 1:][tuple(model.lower.numpy())] = model.coupling.numpy()
            transform[1:, 0] = -transform[1:, 1:] @ b[i].numpy()
            root = np.linalg.solve(transform, np.diag(s[i].numpy()))
            expected = -multivariate_t.logpdf(
                batch[2][i].numpy(), loc[i].numpy(), root @ root.T, df=2 * h[i].item()
            )
            self.assertAlmostEqual(expected, evidence["score"][i].item(), places=8)
        torch.testing.assert_close(
            evidence["score"], evidence["components"].sum(1), atol=1e-10, rtol=1e-10
        )
        self.assertTrue((evidence["components"][:, 2] >= 0).all())

    @torch.no_grad()
    def test_no_center_features_in_prior(self):
        batch = tuple(x.clone() for x in self.batch)
        before = self.model(batch, explain=True)
        batch[2][:, 1:] += 2
        after = self.model(batch, explain=True)
        for key in ("expected", "scale", "shape", "appearance_given_range"):
            torch.testing.assert_close(before[key], after[key])
        self.assertFalse(torch.equal(before["score"], after["score"]))

    def test_semantics_and_unmapped(self):
        allowed = torch.zeros(67, 3, dtype=torch.bool)
        nll, ce = self.model(self.batch, allowed)
        self.assertEqual(ce.item(), 0)
        allowed[0, :2] = True
        changed, label = self.model(self.batch, allowed)
        torch.testing.assert_close(nll, changed)
        logits = self.model(self.batch, explain=True)["appearance_given_range"][0, -3:]
        torch.testing.assert_close(label, -logits.softmax(0)[:2].sum().log())

    @torch.no_grad()
    def test_change_of_units_preserves_scores_and_semantic_likelihood(self):
        model = train.SERVE(**self.model.config)
        model.origin.copy_(torch.arange(9) * 2.0)
        model.unit.copy_(torch.arange(1, 10.0) ** 2)
        model.origin[0] = 2.0
        model.unit[0] = 3.0
        axis, regions, y = self.batch
        other_regions = regions.clone()
        other_regions[:, :, 3] = regions[:, :, 3] * model.unit[0] + model.origin[0]
        other_regions[:, :, 4] = regions[:, :, 4] * model.unit[0]
        other = (axis, other_regions, y * model.unit + model.origin)
        allowed = torch.eye(3, dtype=torch.bool)[torch.arange(len(y)) % 3]
        torch.testing.assert_close(
            model(other), self.model(self.batch), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            model(other, allowed), self.model(self.batch, allowed), rtol=1e-5, atol=1e-5
        )
        a = self.model(self.batch, explain=True)
        b = model(other, explain=True)
        torch.testing.assert_close(
            (b["expected"] - model.origin) / model.unit,
            a["expected"],
            rtol=1e-5,
            atol=1e-5,
        )

    def test_complete_block_coverage(self):
        indices = torch.arange(38117)
        chunks = list(train.blocks((indices, indices + 2)))
        torch.testing.assert_close(torch.cat([a for a, b in chunks]), indices)
        torch.testing.assert_close(torch.cat([b for a, b in chunks]), indices + 2)

    @torch.no_grad()
    def test_save_and_native_output(self):
        torch.manual_seed(901)
        other = train.SERVE(**self.model.config)
        torch.testing.assert_close(
            other.state_dict(), self.model.state_dict(), atol=0, rtol=0
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.pt"
            train.save(path, other, "initial", steps=0)
            loaded = train.restore(torch.load(path, weights_only=True), "cpu")
            evidence = {}
            result = loaded.predict(self.obs, evidence=evidence)
            torch.testing.assert_close(result["score"], self.model(self.batch))
            np.testing.assert_array_equal(result["slots"], self.obs.ids)
            self.assertTrue(torch.equal(result["logits"], self.obs.logits))
            self.assertTrue(torch.equal(result["semantic"], self.obs.logits.argmax(1)))
        with self.assertRaises(ValueError):
            train.restore(dict(kind="conditional-templates"), "cpu")

    def test_registered_static_visibility_and_labels(self):
        points = np.array(
            [[5, 0, 0, 1], [4, 2, 0, 1], [5, -2, 1, 1], [6, 3, 2, 1]], dtype="f"
        )
        pose = np.eye(4)
        pose[0, 3] = 1
        first = nu.Frame(points, np.array([1, 1, 2, 1]), np.arange(4), np.eye(4))
        other = nu.Frame(
            points - [1, 0, 0, 0], np.array([1, 2, 2, 1]), np.arange(3), pose
        )
        rows, registered = nu.registered(first, other, np.array([False, True, False]))
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(registered, points[:, :3])
        self.assertNotIn("movable_object.debris", nu.CLASSES)
        self.assertNotIn("movable_object.trafficcone", nu.CLASSES)

    def test_source_replay_preserves_full_target_pass(self):
        pre = train.epoch_order(0, 28130, 207, 0)
        np.testing.assert_array_equal(np.sort(pre), np.arange(28130))
        used = []
        for epoch in range(3):
            order = train.epoch_order(315, 28130, 207, epoch)
            np.testing.assert_array_equal(
                order, train.epoch_order(315, 28130, 207, epoch)
            )
            np.testing.assert_array_equal(np.sort(order[order < 315]), np.arange(315))
            np.testing.assert_array_equal(
                np.flatnonzero(order >= 315), np.arange(4, 393, 5)
            )
            used.extend(order[order >= 315])
        self.assertEqual(len(set(used)), 234)

    def test_unique_rider_and_coarse_category(self):
        mapping = np.zeros((15, 19), bool)
        mapping[14, [1, 6]] = True
        frame = nu.Frame(
            np.array([[0, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]]),
            np.full(3, 14),
            np.arange(3),
            np.eye(4),
        )
        rider = (14, (6,), np.eye(4), np.array([4.0, 2.0, 2.0]))
        pose = np.eye(4)
        pose[0, 3] = 1
        unresolved = (14, (), pose, np.array([1.0, 1.0, 1.0]))
        scan = nu.Scan(
            Path("scan"), Path("label"), np.eye(3), np.eye(4), (rider, unresolved)
        )
        out = nu.semantic_targets(scan, frame, mapping)
        np.testing.assert_array_equal(
            out[:, [1, 6]], [[False, True], [True, True], [True, True]]
        )

    def test_matching_uses_original_slots_with_holes(self):
        pitch = np.linspace(0.4, -0.4, 128)
        slots = np.arange(128) * 1024 + np.arange(128)
        cloud = np.stack((np.cos(pitch), np.zeros(128), np.sin(pitch), np.ones(128)), 1)
        sample = dict(slots=slots, slot_count=128 * 1024, xyzi=cloud)
        retained = train.matched_rows(
            sample, np.array([-0.6, pitch[87], pitch[19], 0.7])
        )
        np.testing.assert_array_equal(retained, [19, 87])
        np.testing.assert_array_equal(slots[retained] // 1024, [19, 87])
