"""Numerical regressions for the single native scoring path and its learned extensions."""
import unittest

import numpy as np
import torch

import prepare
import train


@unittest.skipUnless(train.APPEARANCE_SOURCE.is_file(), "requires the connected-surface R3 weights")
class UnifiedPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Small CPU inputs exercise the actual checkpoint without using the training GPU.
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, threads)
        saved = torch.load(train.APPEARANCE_SOURCE, map_location="cpu", weights_only=True)
        state = saved["model"]
        width = saved["native_width"]
        classes = state["input_mean"].numel() - 56
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(718)
            cls.reference = train.NativeR3(width, classes).eval()
            cls.reference.load_state_dict({k: state[k] for k in cls.reference.state_dict()})
            xyz = np.random.default_rng(731).normal(size=(173, 3)).astype(np.float32)
            cls.obs = prepare.PointObservations(xyz, np.arange(len(xyz)) * 2,
                                                torch.randn(len(xyz), width), torch.randn(len(xyz), classes),
                                                tuple(map(str, range(classes))))

    @torch.inference_mode()
    def test_exact_parent_state_through_deployment(self):
        model = train.FunctionPreservingATG.from_reference(self.reference, width=16, seed=1)
        parent_evidence, learned_evidence = {}, {}
        expected = self.reference.predict(self.obs, evidence=parent_evidence)
        observed = model.predict(self.obs, evidence=learned_evidence)
        for name, parent in parent_evidence.items():
            torch.testing.assert_close(learned_evidence[name], parent, atol=0, rtol=0, msg=name)
        for name in ("score", "logits", "semantic"):
            torch.testing.assert_close(observed[name], expected[name], atol=0, rtol=0, msg=name)
        np.testing.assert_array_equal(observed["slots"], expected["slots"])

    def test_pre_and_post_updates_reach_deployed_score(self):
        with torch.no_grad():
            parent_score = self.reference.predict(self.obs)["score"]
        for stage in ("appearance", "pre", "post"):
            with self.subTest(stage=stage):
                model = train.FunctionPreservingATG.from_reference(self.reference, width=16, seed=1)
                with torch.no_grad():
                    if stage == "appearance":
                        model.expansion["appearance"].weight[2, 0] = 0.5
                    elif stage == "pre":
                        model.expansion["joint_residual"].weight[2, 0] = 0.5
                    else:
                        model.query_delta.weight[2, 0] = 0.5
                        model.key_delta.weight[3, 0] = 0.5
                score = model.predict(self.obs)["score"]
                self.assertGreater((score - parent_score).abs().max().item(), 0)
                (score * torch.linspace(0.2, 1.2, len(score))).mean().backward()
                gradient = (model.hierarchy.appearance[0].weight.grad if stage == "appearance"
                            else model.interaction.linear1.weight.grad)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.norm().item(), 0)

    @torch.inference_mode()
    def test_template_knowledge_preserves_independent_distances_after_projection_updates(self):
        model = train.FunctionPreservingATG.from_reference(self.reference, width=16)
        for name in ("geometry", "appearance", "joint_residual"):
            model.expansion[name].weight[0, 0] = .5
        before, after = {}, {}
        model.predict(self.obs, evidence=before)
        model.template_identity[:, :, 0] += 5.
        model.predict(self.obs, evidence=after)
        for name in ("appearance_radius", "geometry_distance"):
            torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(before["joint_distance"], after["joint_distance"]))


class TrainingObservationTests(unittest.TestCase):
    def test_physical_target_is_a_symmetric_distance_on_observed_patches(self):
        rng = np.random.default_rng(2)
        xyz = rng.uniform(-.32, .32, (48, 3)).astype(np.float32)
        obs = prepare.PointObservations(xyz, np.arange(len(xyz)), torch.zeros(len(xyz), 2),
                                        torch.zeros(len(xyz), 2), ("a", "b"))
        rows = np.array([13, 4, 9, 13, 1])
        observed = train.physical_patches(obs, rows)
        other = observed.roll(1, 0)
        torch.testing.assert_close(train.physical_targets(observed, observed), torch.zeros(len(rows)))
        distance = train.physical_targets(observed, other)
        self.assertTrue((distance >= 0).all())
        self.assertTrue((distance > 0).any())
        torch.testing.assert_close(distance, train.physical_targets(other, observed))
        self.assertTrue(torch.isnan(train.physical_targets(observed, torch.zeros_like(observed))).all())

    def test_repeats_require_three_stable_scans(self):
        frames = np.repeat(np.arange(3), 3)
        world = np.tile(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]), (3, 1))
        world[[4, 7], 2] = [.1, .2]
        data = dict(frame=frames, world=world, normal_world=np.tile([0., 0., 1.], (9, 1)),
                    surface_valid=np.ones(9, dtype=bool))
        labels = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 2])
        np.testing.assert_array_equal(train.surface_repeats(data, labels), [[0, 3], [3, 6]])
        separated = dict(data, frame=frames * 2)
        self.assertEqual(train.surface_repeats(separated, labels).shape, (0, 2))


class RegionGradientTests(unittest.TestCase):
    def test_region_statistics_gradient(self):
        # Non-tied ranks and separated groups keep the selected representatives fixed
        # under finite differences. A singleton exercises the zero-spread subgradient.
        group = np.array([0, 1, 0, 0, 1, 0, 2, 1])
        counts = np.bincount(group)
        values = torch.tensor([1., -1., 2.5, -2., 3., 4., 7., 0.3], requires_grad=True)
        weights = torch.arange(1, 16).reshape(3, 5) / 16

        def objective(score):
            return (train.RegionStatistics.apply(score, group, counts) * weights).sum()

        analytical, = torch.autograd.grad(objective(values), values)
        with torch.no_grad():
            steps = torch.eye(len(values)) * 0.01
            numerical = torch.stack([(objective(values + h) - objective(values - h)) / 0.02 for h in steps])
        torch.testing.assert_close(analytical, numerical, rtol=3e-4, atol=2e-4)
