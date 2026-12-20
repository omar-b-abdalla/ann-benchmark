"""Cross-check against the official SIFT1M ground truth; skipped without the data."""

from pathlib import Path

import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset, read_fvecs, read_ivecs
from annbench.groundtruth import compute_ground_truth

SIFT_DIR = Path(__file__).resolve().parents[1] / "data" / "sift"
N_CHECK_QUERIES = 100
K_OFFICIAL = 100  # the official file lists 100 neighbours per query

pytestmark = pytest.mark.skipif(
    not (SIFT_DIR / "sift_groundtruth.ivecs").exists(), reason="data/sift not present"
)


def test_matches_official_ground_truth_except_ties() -> None:
    base = read_fvecs(SIFT_DIR / "sift_base.fvecs")
    queries = read_fvecs(SIFT_DIR / "sift_query.fvecs", N_CHECK_QUERIES)
    official = read_ivecs(SIFT_DIR / "sift_groundtruth.ivecs", N_CHECK_QUERIES).astype(np.int64)
    ours = compute_ground_truth(base, queries, k=K_OFFICIAL)

    base64, queries64 = base.astype(np.float64), queries.astype(np.float64)
    mismatches = []
    for q in range(N_CHECK_QUERIES):
        for rank in np.flatnonzero(ours.ids[q] != official[q]):
            official_id = official[q, rank]
            official_sq = float(np.sum((queries64[q] - base64[official_id]) ** 2))
            mismatches.append(
                (
                    q,
                    int(rank),
                    int(ours.ids[q, rank]),
                    ours.sq_distances[q, rank],
                    int(official_id),
                    official_sq,
                )
            )
    n_slots = N_CHECK_QUERIES * K_OFFICIAL
    print(
        f"\nexact position matches: {n_slots - len(mismatches)}/{n_slots} "
        f"({1 - len(mismatches) / n_slots:.4%})"
    )
    for q, rank, our_id, our_sq, off_id, off_sq in mismatches:
        print(
            f"  query {q:3d} rank {rank:2d}: ours id {our_id:7d} d^2={our_sq:.0f}  "
            f"official id {off_id:7d} d^2={off_sq:.0f}"
        )
    # Every mismatch must be a reordering of ids at exactly the same distance.
    assert all(our_sq == off_sq for _, _, _, our_sq, _, off_sq in mismatches)


def test_full_sift_row_ids_are_identity() -> None:
    dataset = load_dataset(DatasetSpec("sift1m", 1_000_000, 10, 128, 0, 1_000), SIFT_DIR)
    assert np.array_equal(dataset.row_ids, np.arange(1_000_000))
    assert dataset.metadata["base_subset"] == "sorted_prefix_of_seeded_permutation"
    assert dataset.metadata["query_subset"] == "sorted_prefix_of_seeded_permutation"


def test_sift_subset_rows_match_the_file() -> None:
    dataset = load_dataset(DatasetSpec("sift1m", 1_000, 10, 128, 0, 100), SIFT_DIR)
    full = read_fvecs(SIFT_DIR / "sift_base.fvecs")
    assert np.array_equal(dataset.base, full[dataset.row_ids])
    all_queries = read_fvecs(SIFT_DIR / "sift_query.fvecs")
    assert np.array_equal(dataset.queries, all_queries[dataset.query_row_ids])


def test_random_queries_match_official_through_query_row_ids() -> None:
    # Full base (row_ids = identity) and 50 random queries: our top-10 must equal the
    # official file's rows query_row_ids, except at distance ties.
    dataset = load_dataset(DatasetSpec("sift1m", 1_000_000, 50, 128, 0, 1_000), SIFT_DIR)
    ours = compute_ground_truth(dataset.base, dataset.queries, k=10)
    official = read_ivecs(SIFT_DIR / "sift_groundtruth.ivecs")[dataset.query_row_ids, :10]
    for q, rank in zip(*np.nonzero(ours.ids != official), strict=True):
        diff = dataset.queries[q].astype(np.float64) - dataset.base[official[q, rank]]
        assert ours.sq_distances[q, rank] == np.dot(diff, diff)
