"""Exact ground truth: distance block, tie-safe selection, chunking, cache."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import (
    cache_key,
    cache_path,
    compute_ground_truth,
    load_or_compute,
    queries_per_chunk,
    select_top_k,
    squared_distance_block,
)
from annbench.metrics import recall_at_k


def points_1d(values: list[float]) -> np.ndarray:
    """Base vectors on a line; with query 0 their distances are the absolute values."""
    return np.array(values, dtype=np.float32).reshape(-1, 1)


QUERY_AT_ZERO = np.zeros((1, 1), dtype=np.float32)


def naive_top_k(base: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Reference: a double loop over (query, base) with direct differences in float64."""
    ids = np.empty((len(queries), k), dtype=np.int64)
    dists = np.empty((len(queries), k))
    for i, q in enumerate(queries.astype(np.float64)):
        row = [(float(np.sum((q - x) ** 2)), j) for j, x in enumerate(base.astype(np.float64))]
        row.sort()  # by distance, then id
        ids[i] = [j for _, j in row[:k]]
        dists[i] = [dist for dist, _ in row[:k]]
    return ids, dists


def test_brief_tie_example() -> None:
    # Ids a=0, b=1, c=2, d=3 at distances 1, 2, 4, 4; k=3.
    gt = compute_ground_truth(points_1d([1, 2, 4, -4]), QUERY_AT_ZERO, k=3)
    assert gt.ids.tolist() == [[0, 1, 2]]  # c, the lower id, wins the tie
    assert gt.n_ties == 1
    assert recall_at_k(np.array([[0, 1, 3]]), gt.ids) == pytest.approx(2 / 3)


def test_lecture_example() -> None:
    base = np.array([[1, 1], [2, 1], [2, 3], [8, 2], [9, 3], [6, 8]], dtype=np.float32)
    query = np.array([[1.2, 1.5]], dtype=np.float32)
    gt = compute_ground_truth(base, query, k=3)
    assert gt.ids.tolist() == [[0, 1, 2]]  # p1, p2, p3
    assert gt.sq_distances[0] == pytest.approx([0.29, 0.89, 2.89], rel=1e-6)


def test_cancellation_float64_vs_float32() -> None:
    x = np.array([[3000, 3000]], dtype=np.float32)
    q = np.array([[3000, 3001]], dtype=np.float32)
    x64, q64 = x.astype(np.float64), q.astype(np.float64)
    block64 = squared_distance_block(q64, x64, np.einsum("ij,ij->i", x64, x64))
    assert block64[0, 0] == 1.0
    block32 = squared_distance_block(q, x, np.einsum("ij,ij->i", x, x))  # same code, float32
    assert block32.dtype == np.float32
    assert block32[0, 0] == 0.0


@pytest.mark.parametrize("chunk_size", [1, 7, 23, None])
def test_matches_naive_double_loop(chunk_size: int | None) -> None:
    rng = np.random.default_rng(1)
    base = rng.random((200, 16), dtype=np.float32)
    queries = rng.random((23, 16), dtype=np.float32)  # 7 does not divide 23
    gt = compute_ground_truth(base, queries, k=5, chunk_size=chunk_size)
    ids, dists = naive_top_k(base, queries, k=5)
    assert np.array_equal(gt.ids, ids)
    assert np.allclose(gt.sq_distances, dists, rtol=1e-9, atol=1e-12)


def test_duplicates_come_back_lower_id_first() -> None:
    v, w = [0.5, 0.5], [9.0, 9.0]
    base = np.array([w, v, w, v, v], dtype=np.float32)
    gt = compute_ground_truth(base, np.array([[0.5, 0.6]], dtype=np.float32), k=2)
    assert gt.ids.tolist() == [[1, 3]]
    assert gt.n_ties == 1  # id 4 is at the same distance as the 2nd


def test_tie_inside_top_k_is_not_counted() -> None:
    # 9th and 10th neighbours tie at 9, the 11th is farther: no tie across the boundary.
    gt = compute_ground_truth(points_1d([1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 11]), QUERY_AT_ZERO, k=10)
    assert gt.n_ties == 0
    # 10th and 11th tie: counted.
    gt = compute_ground_truth(points_1d([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10]), QUERY_AT_ZERO, k=10)
    assert gt.n_ties == 1


def test_select_top_k_returns_copies() -> None:
    block = np.array([[3.0, 1.0, 2.0], [0.5, 0.25, 4.0]])
    ids, dists, _ = select_top_k(block, k=2)
    assert not np.shares_memory(dists, block)
    block[:] = -1.0  # what the sqrt pass does to the block afterwards
    assert ids.tolist() == [[1, 2], [1, 0]]
    assert dists.tolist() == [[1.0, 2.0], [0.25, 0.5]]


def test_queries_per_chunk() -> None:
    assert queries_per_chunk(n_base=1_000, memory_budget_mb=1.0) == 125  # 10^6 / 8000
    with pytest.raises(ValueError):
        queries_per_chunk(n_base=1_000_000, memory_budget_mb=1.0)  # one row is 8 MB


def test_same_seed_gives_identical_arrays() -> None:
    spec = DatasetSpec("uniform", n=500, n_queries=20, d=8, seed=3, train_size=100)
    first_data, second_data = load_dataset(spec), load_dataset(spec)
    assert np.array_equal(first_data.base, second_data.base)
    assert np.array_equal(first_data.queries, second_data.queries)
    assert np.array_equal(first_data.train, second_data.train)
    first = compute_ground_truth(first_data.base, first_data.queries, 5)
    second = compute_ground_truth(second_data.base, second_data.queries, 5)
    assert np.array_equal(first.ids, second.ids)
    assert np.array_equal(first.sq_distances, second.sq_distances)
    assert np.array_equal(first.mean_distances, second.mean_distances)


def test_cache_hit_and_miss(tmp_path: Path) -> None:
    spec = DatasetSpec("uniform", n=300, n_queries=10, d=4, seed=0, train_size=100)
    dataset = load_dataset(spec)
    gt, hit = load_or_compute(dataset, k=5, cache_dir=tmp_path)
    assert not hit
    cached, hit = load_or_compute(dataset, k=5, cache_dir=tmp_path)
    assert hit
    assert np.array_equal(cached.ids, gt.ids) and cached.n_ties == gt.n_ties
    _, hit = load_or_compute(dataset, k=4, cache_dir=tmp_path)
    assert not hit  # k is part of the key
    other = load_dataset(dataclasses.replace(spec, seed=1))
    _, hit = load_or_compute(other, k=5, cache_dir=tmp_path)
    assert not hit  # so is every data parameter


def test_subset_rules_change_cache_key() -> None:
    rule = "sorted_prefix_of_seeded_permutation"
    first_n = {"name": "sift1m", "n": 100_000, "n_queries": 1_000}
    random_base = {**first_n, "base_subset": rule}
    random_both = {**random_base, "query_subset": rule}
    keys = {cache_key(first_n, 10), cache_key(random_base, 10), cache_key(random_both, 10)}
    assert len(keys) == 3


def test_cache_file_with_other_stored_key_is_a_miss(tmp_path: Path) -> None:
    dataset = load_dataset(DatasetSpec("uniform", n=100, n_queries=5, d=4, seed=0, train_size=50))
    path = cache_path(tmp_path, dataset, k=3)
    np.savez(
        path,
        key=np.array("some other key"),
        ids=np.zeros((5, 3), dtype=np.int64),
        sq_distances=np.zeros((5, 3)),
        n_ties=np.array(0),
        mean_distances=np.zeros(5),
    )
    gt, hit = load_or_compute(dataset, k=3, cache_dir=tmp_path)
    assert not hit
    assert gt.sq_distances.any()  # recomputed, not the planted zeros
