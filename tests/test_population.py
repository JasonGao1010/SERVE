"""Verify evaluation eligibility separately from the learned model."""

import json

import numpy as np

import prepare as p


def test_slots_and_inclusive_limits():
    xyzi = np.zeros((7, 4), dtype=np.float32)
    xyzi[:, 0] = [0, 2.49, 2.5, 50, 50.01, 5, 5]
    xyzi[:, 3] = 1
    labels = np.array([1, 2, 1, 2, 1, 0, (9 << 16) | 2], dtype=np.uint32)
    frame = p.Frame(0, xyzi, np.eye(4), labels)
    np.testing.assert_array_equal(p.point_targets(frame), [-1, -1, 0, 1, -1, -1, 1])


def test_archived_validation_membership_and_order():
    manifest = p.load_manifest(p.VALIDATION, "val")
    selected = [i for i, row in enumerate(manifest["records"]) if row["anomaly"] >= 5]
    assert selected == [i for i, row in enumerate(manifest["records"]) if row["eligible"]]
    subset = p.subset_manifest(manifest, selected)
    cfg = json.loads((p.ROOT / "config.json").read_text())
    archive = json.loads((p.ROOT / "reference/result.json").read_text())
    assert subset["sha256"] == cfg["portable_population_sha256"]
    assert len(selected) == archive["scans"]
    assert sum(r["normal"] + r["anomaly"] for r in subset["records"]) == archive["points"]
