"""Regression tests for the neighborhood intervention and reference event."""

import numpy as np
import torch

from src.model import (
    ConditionalReferences,
    paired_context_permutation,
    surrounding_context,
)


def test_only_occupied_face_neighbors_vote_once():
    xyz = np.array([[0, 0, 0], [0.4, 0, 0], [1, 0, 0], [1.1, 0, 0], [-1, 0, 0], [1, 1, 0]])
    value = np.array([[12.0], [23.0], [1.0], [3.0], [8.0], [32.0]])
    # Two points in the positive x cell count as a single vote of 2.
    context, count = surrounding_context(xyz, value, 1, [0, 1])
    np.testing.assert_array_equal(context, [[5.0], [5.0]])
    np.testing.assert_array_equal(count, [2, 2])
    context, count = surrounding_context(xyz, value, 1, [0], np.array([1, 1, 0, 0, 1, 1], bool))
    np.testing.assert_array_equal(context, [[8.0]])
    np.testing.assert_array_equal(count, [1])


def test_four_reference_event_and_empty_neighborhood():
    head = ConditionalReferences(8)
    with torch.no_grad():
        head.network[-1].bias[4:] = np.log(3)
    context = torch.zeros((3, 40))
    context[1, 19] = 1 / 6
    context[2, 39] = 1 / 6
    ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3], [3, 0, 2, 1]])
    surprise, weights = head.surprise(context, torch.tensor([9.0, 20.0, 40.0]), ids, weights=True)
    # Identical priors put half of the probability on the first four entries.
    # Either occupied neighborhood changes that probability to one quarter.
    torch.testing.assert_close(surprise, torch.tensor([1.0, 2.0, 2.0]).log())
    torch.testing.assert_close(weights, torch.full_like(weights, 0.25))


def test_distance_band_boundaries():
    distance = torch.tensor([2.5, 9.999, 10.0, 20.0, 35.0, 50.0])
    assert ConditionalReferences.range_band(distance).tolist() == [0, 0, 1, 2, 3, 3]


def test_intervention_preserves_frame_class_and_range_strata():
    keys = torch.tensor([[1, 2, 0], [1, 2, 0], [1, 2, 1], [1, 3, 0], [2, 2, 0]])
    order = paired_context_permutation(*keys.T)
    assert order.tolist() == [1, 0, 2, 3, 4]
    torch.testing.assert_close(keys[order], keys)
