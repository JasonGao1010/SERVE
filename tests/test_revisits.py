"""Check original-row identity, split boundaries and static patch controls."""

import unittest

import numpy as np

import revisits


def scan(world, pose=None):
    pose = np.eye(4) if pose is None else pose
    xyz = (np.asarray(world) - pose[:3, 3]) @ pose[:3, :3]
    n = len(xyz)
    return dict(
        xyzi=np.column_stack((xyz, np.zeros(n))).astype(np.float32),
        pose=pose,
        normal=np.ones(n, dtype=bool),
        raw_label=np.full(n, 40),
        instance=np.zeros(n, dtype=np.int32),
    )


class RegisteredPatches(unittest.TestCase):
    def test_disjoint_fit_and_probe(self):
        all_frames = [(i, None) for i in range(350)]
        fit = [r for r in all_frames if r[0] % 10 != 9]
        probe = all_frames[9::10]
        self.assertEqual([r for g in revisits.triples(fit) for r in g], fit)
        self.assertEqual([r for g in revisits.triples(probe) for r in g], probe[:-2])
        with self.assertRaises(ValueError):
            list(revisits.triples(all_frames))

    def test_world_transform_and_donor_multiset(self):
        world = np.array([[5, 0, 0], [0, 5, 0], [-5, 0, 0], [0, -5, 0], [0, -7, 0]])
        pose = np.array([[0.0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        scans = scan(world, pose), scan(world[::-1]), scan(world)
        for raw in scans:
            raw["raw_label"][2] = 80
        left, center, right, donor, valid = revisits.match(*scans)
        np.testing.assert_array_equal(left, np.arange(5))
        np.testing.assert_array_equal(center, left[::-1])
        np.testing.assert_array_equal(right, left)
        self.assertEqual(valid.sum(), 2)
        self.assertFalse(valid[2] or valid[4])
        np.testing.assert_array_equal(donor[valid], right[valid][::-1])
        np.testing.assert_array_equal(donor[~valid], right[~valid])

    def test_motion_eligibility_ambiguity_and_static_instance(self):
        xyz = [[i, 0, 0] for i in range(5, 12)]
        a, b, c = scan(xyz), scan(xyz), scan(xyz + [[11.1, 0, 0]])
        for frame in (a, b, c):
            frame["raw_label"][:3] = [252, 10, 10]
            frame["instance"][:3] = 8
        b["instance"][1] = 9
        b["raw_label"][3] = 50
        b["normal"][4] = False
        c["xyzi"][5, 0] += 0.16
        c["xyzi"][6, 0] -= 0.10
        left, center, right, donor, valid = revisits.match(a, b, c)
        for rows in (left, center, right, donor):
            np.testing.assert_array_equal(rows, [2])
        self.assertFalse(valid.any())
        a["normal"][:] = False
        self.assertTrue(all(len(rows) == 0 for rows in revisits.match(a, b, c)))
