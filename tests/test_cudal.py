"""CUDAL has different raw inlier semantics and repeated scan exports."""

import unittest

import numpy as np

import cudal


class CudalReader(unittest.TestCase):
    def test_raw_semantics_boundaries_and_duplicate_conflict(self):
        labels = np.array(
            [0, 1, 2, 52, 99, 44, 253 | (4 << 16), 10, 40, 2, 40], np.uint32
        )
        xyzi = np.zeros((len(labels), 4), np.float32)
        xyzi[:, 0] = [4, 5, 6, 7, 8, 2.5, 50, 50.01, 9, 9, 2.49]
        slots, offset, ambiguous = cudal._select(xyzi, labels)
        np.testing.assert_array_equal(slots, [5, 6])
        self.assertEqual((offset, ambiguous), (0, 2))
        np.testing.assert_array_equal(cudal.MAPPING[labels[slots] & 65535], [9, 6])
        with self.assertRaises(ValueError):
            cudal._select(xyzi, labels[:-1])
        with self.assertRaises(ValueError):
            cudal.read(34, 0)

    def test_repeated_export_preserves_source_slots(self):
        xyzi = np.array([[5, 0, 0, 13], [6, 0, 0, 100]] * 2, np.float32)
        xyzi[:2, 3] /= 4000
        xyzi[2:, 3] /= 3500
        labels = np.array([10, 40] * 2, np.uint32)
        slots, offset, ambiguous = cudal._select(xyzi, labels)
        np.testing.assert_array_equal(slots, [2, 3])
        self.assertEqual((offset, ambiguous), (2, 0))
        labels[2] += 1 << 16
        with self.assertRaises(ValueError):
            cudal._select(xyzi, labels)
