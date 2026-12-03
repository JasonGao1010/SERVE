"""Regression checks for pooled STU thresholds and cross-trial diagnostics."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import prepare as p
from serve.evaluate import complementary_recall, matched_recall, normal_cohort
from vendor.stu.compute_point_level_ood import PointOODMetricsCalculator


class ReviewTests(unittest.TestCase):
    def test_official_thresholds(self):
        rng = np.random.default_rng(206)
        for positives in (1, 19, 20, 21, 100):
            y = np.r_[np.ones(positives), np.zeros(41)].astype(int)
            for values in (np.zeros(len(y)), np.arange(len(y)), -np.arange(len(y)),
                           rng.integers(0, 5, len(y)), np.r_[np.ones(positives-1), np.zeros(42)]):
                for order in (np.arange(len(y)), rng.permutation(len(y))):
                    labels, scores = y[order], values[order].astype(np.float32)
                    calc = PointOODMetricsCalculator()
                    calc.all_scores, calc.all_labels = [scores], [labels]
                    measured = p.rank_metrics(scores[labels == 0], scores[labels == 1])
                    for key, expected in calc.compute_metrics().items():
                        self.assertAlmostEqual(measured[key], expected, places=10)

    def test_recovery_cohorts_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp)/name for name in ("appearance","geometry","agformer")]
            budget = p.trial_budget(dict(screen=True))
            for path, ood in zip(dirs, ([2,2,0,0], [2,0,2,0], [2,2,0,2])):
                path.mkdir()
                np.save(path/"scores.npy", np.r_[[0,0,1,1], ood])
                np.save(path/"labels.npy", [0,0,0,0,1,1,1,1])
                (path/"result.json").write_text(json.dumps(dict(variant=path.name, manifest_sha256="fixture", budget=budget)))
            result = complementary_recall(dirs[2], dirs[0], dirs[1], .25)
            self.assertEqual([c["joint_detected"] for c in result["ood_cohorts"].values()], [1,1,0,1])
            self.assertEqual(result["operating_points"]["agformer"]["actual_fpr"], 0.)
            self.assertNotEqual(p.trial_budget(dict(confirm=True)), budget)
            self.assertNotEqual(p.trial_budget(dict(confirm=True)), p.trial_budget(dict(frozen_epochs=1,joint_epochs=1)))

    def test_normal_cohort_at_tied_development_threshold(self):
        positives = np.array([3]*18 + [1,1])
        wrong = np.array([4,1,1,0,0])
        result = matched_recall(positives, wrong)
        self.assertEqual(result["threshold"], 1)
        self.assertEqual(result["tie_acceptance"], .5)
        self.assertEqual(result["inclusive_ood_recall"], 1)
        self.assertEqual(result["achieved_weighted_recall"], .95)
        self.assertEqual(result["id_wrong_count"], 5)
        self.assertEqual(result["id_wrong_fpr"], .4)
        self.assertIsNone(matched_recall(positives, wrong[:0])["id_wrong_fpr"])

    def test_candidate_uses_original_errors_in_normal_point_order(self):
        class Model:
            checkpoint_sha256 = p.BASELINE_SHA

            def __init__(self, prediction):
                self.prediction = torch.tensor(prediction)

            def predict(self, sample):
                return dict(score=torch.tensor([1., 100., 3., 2.]), semantic=self.prediction)

        record = dict(scene="206", frame=360)
        raw = dict(fine=np.array([2, -1, 1, 1]), xyzi=np.ones((4,4), np.float32))
        positives = np.array([2.] * 20)
        with tempfile.TemporaryDirectory() as temp, patch.object(p, "stu_normal_split", return_value=([], [record], [])), \
                patch.object(p, "read_normal_record", return_value=raw), patch.object(p, "to_device", side_effect=lambda x, d: x):
            base, candidate = Path(temp)/"base", Path(temp)/"candidate"
            base.mkdir()
            candidate.mkdir()
            result = normal_cohort(Model([2,0,0,1]), base, None, positives)
            p.write_json(base/"result.json", dict(result, checkpoint_sha256=p.BASELINE_SHA))
            result = normal_cohort(Model([0,0,1,1]), candidate, base, positives)
            self.assertEqual(result["normal_valid_count"], 3)
            self.assertEqual(result["reference_matched_recall"]["id_wrong_count"], 1)
            self.assertEqual(result["reference_matched_recall"]["id_wrong_fpr"], 1)
            self.assertEqual(result["matched_recall"]["id_wrong_fpr"], 0)
            self.assertEqual(result["normal_class_false_positives"]["parking"]["points"], 0)
