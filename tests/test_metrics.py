"""recall_at_k as the brief defines it."""

import numpy as np
import pytest

from annbench.metrics import recall_at_k


def test_ground_truth_against_itself_is_one() -> None:
    true_ids = np.array([[0, 1, 2], [5, 4, 3]], dtype=np.int64)
    assert recall_at_k(true_ids.copy(), true_ids) == 1.0


def test_order_within_a_row_does_not_matter() -> None:
    true_ids = np.array([[0, 1, 2]], dtype=np.int64)
    assert recall_at_k(np.array([[2, 0, 1]]), true_ids) == 1.0


def test_minus_one_is_a_miss() -> None:
    true_ids = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    found = np.array([[0, -1, -1], [3, 4, 5]], dtype=np.int64)
    assert recall_at_k(found, true_ids) == pytest.approx((1 / 3 + 1) / 2)


def test_duplicated_id_counts_once() -> None:
    true_ids = np.array([[0, 1, 2]], dtype=np.int64)
    assert recall_at_k(np.array([[0, 0, 0]]), true_ids) == pytest.approx(1 / 3)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        recall_at_k(np.zeros((2, 3), dtype=np.int64), np.zeros((2, 4), dtype=np.int64))
