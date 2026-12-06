"""Normal template scale assignment depends on distinct scans as well as returns."""

import unittest

import torch

from train import AnchoredMetric


class CoverageTests(unittest.TestCase):
    def test_sparse_unobserved_and_degenerate_modes_are_distinguished(self):
        metric = AnchoredMetric(1, 4)
        metric.anchors[:, 0] = torch.tensor([0., 10., 20., 30.])
        # The first mode has independent observations with positive spread.
        # The second has many returns confined to two scans. Twenty scans
        # see the third mode at the same distance. The fourth has no wins.
        offsets = torch.linspace(.1, 1., 20)
        coordinates = torch.cat((offsets, 10 + offsets, torch.full_like(offsets, 21.)))[:, None]
        scans = torch.cat((torch.arange(20), torch.arange(20) % 2, torch.arange(20)))
        report = metric.calibrate(coordinates, scans)
        self.assertEqual(report["occupancy"]["scans"], [20, 2, 20, 0])
        self.assertEqual(report["occupancy"]["points"], [20, 20, 20, 0])
        self.assertEqual(report["occupancy"]["total_scans"], 20)
        self.assertEqual(report["scale_reason"],
                         ["individual", "fewer_than_20_scans", "zero_mode_iqr", "unobserved"])
        self.assertEqual(report["individual_modes"], 1)
        self.assertEqual(report["pooled_modes"], 3)
        torch.testing.assert_close(metric.radius[1:], torch.full((3,), report["pooled_radius"]))
        torch.testing.assert_close(metric.spread[1:], torch.full((3,), report["pooled_spread"]))


if __name__ == "__main__":
    unittest.main()
