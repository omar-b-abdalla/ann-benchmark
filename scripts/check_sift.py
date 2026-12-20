"""Checks on the SIFT1M files that support decisions D12 (base subset) and D15 (float64).

Usage:
    uv run python scripts/check_sift.py [--data-dir data/sift] [--seed 0]

Prints:
1. whether every base and query value is a whole number, and the largest squared norm
   compared with 2^24 (the largest integer float32 represents exactly);
2. the first 100k base vectors against a seeded random 100k, on the same 200 queries:
   mean vector norm and the distance-ratio diagnostic;
3. from the official ground truth (column 0, no new search): for each block of 1,000
   queries, how many nearest neighbours fall in each block of 100k base rows, and the
   median nearest-neighbour distance of the query block;
4. for the first 100 queries, the id pairs on which our exact top-100 and the official one
   disagree, and how many of those pairs are exactly identical base vectors.
"""

import argparse
from pathlib import Path

import numpy as np

from annbench.datasets import (
    SIFT_BASE_FILE,
    SIFT_GROUNDTRUTH_FILE,
    SIFT_QUERY_FILE,
    read_fvecs,
    read_ivecs,
)
from annbench.groundtruth import compute_ground_truth, distance_ratio_summary

SUBSET_SIZE = 100_000
N_QUERIES = 200
K = 10
FLOAT32_EXACT_INTEGER_LIMIT = 2**24
QUERY_BLOCK = 1_000
BASE_BLOCK = 100_000
N_TIE_QUERIES = 100
K_OFFICIAL = 100


def report_values(name: str, vectors: np.ndarray) -> None:
    """Print whether all values are whole numbers and the largest squared norm."""
    whole = bool(np.all(vectors == np.round(vectors)))
    vectors64 = vectors.astype(np.float64)
    max_sq_norm = float(np.einsum("ij,ij->i", vectors64, vectors64).max())
    print(
        f"{name:8s} whole numbers: {whole}  min {vectors.min():.0f}  max {vectors.max():.0f}  "
        f"max squared norm {max_sq_norm:,.0f}  "
        f"(2^24 = {FLOAT32_EXACT_INTEGER_LIMIT:,}; ratio {max_sq_norm / 2**24:.3f})"
    )


def report_subset(label: str, base: np.ndarray, queries: np.ndarray) -> None:
    """Print the mean norm and the diagnostic of one base subset."""
    mean_norm = float(np.linalg.norm(base.astype(np.float64), axis=1).mean())
    summary = distance_ratio_summary(compute_ground_truth(base, queries, K))
    print(
        f"{label:12s} mean norm {mean_norm:8.2f}  "
        f"ratio/1st median {summary['first_median']:.3f} "
        f"[p10 {summary['first_p10']:.3f}, p90 {summary['first_p90']:.3f}]  "
        f"ratio/{K}th median {summary['kth_median']:.3f} "
        f"[p10 {summary['kth_p10']:.3f}, p90 {summary['kth_p90']:.3f}]"
    )


def report_neighbour_location(base: np.ndarray, queries: np.ndarray, official: np.ndarray) -> None:
    """Table: rows are query blocks, columns base blocks, cells count nearest neighbours."""
    nearest = official[:, 0].astype(np.int64)
    diff = queries.astype(np.float64) - base[nearest].astype(np.float64)
    nearest_distance = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    n_query_blocks = len(queries) // QUERY_BLOCK
    n_base_blocks = len(base) // BASE_BLOCK
    header = " ".join(f"{b * BASE_BLOCK // 1000:>4d}k" for b in range(n_base_blocks))
    print(f"queries     base block start: {header}   median NN dist")
    for qb in range(n_query_blocks):
        rows = slice(qb * QUERY_BLOCK, (qb + 1) * QUERY_BLOCK)
        counts = np.bincount(nearest[rows] // BASE_BLOCK, minlength=n_base_blocks)
        cells = " ".join(f"{c:>5d}" for c in counts)
        label = f"{qb * QUERY_BLOCK:>5d}-{(qb + 1) * QUERY_BLOCK - 1:<5d}"
        print(f"{label}                   {cells}   {np.median(nearest_distance[rows]):8.1f}")


def report_tied_pairs(base: np.ndarray, queries: np.ndarray, official: np.ndarray) -> None:
    """Pairs where our exact top-100 and the official one disagree: are they duplicates?"""
    ours = compute_ground_truth(base, queries[:N_TIE_QUERIES], K_OFFICIAL)
    pairs: set[tuple[int, int]] = set()
    for q in range(N_TIE_QUERIES):
        for rank in np.flatnonzero(ours.ids[q] != official[q, :K_OFFICIAL]):
            a, b = int(ours.ids[q, rank]), int(official[q, rank])
            pairs.add((min(a, b), max(a, b)))
    identical = [pair for pair in pairs if np.array_equal(base[pair[0]], base[pair[1]])]
    print(
        f"first {N_TIE_QUERIES} queries: {len(pairs)} distinct disagreeing id pairs, "
        f"{len(identical)} of them identical base vectors"
    )
    for a, b in sorted(set(pairs) - set(identical)):
        n_differ = int(np.count_nonzero(base[a] != base[b]))
        print(f"  not identical: ids {a} and {b} differ in {n_differ} of {base.shape[1]} values")


def main() -> None:
    """Run both checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/sift"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = read_fvecs(args.data_dir / SIFT_BASE_FILE)
    queries = read_fvecs(args.data_dir / SIFT_QUERY_FILE)
    report_values("base", base)
    report_values("queries", queries)

    rows = np.sort(np.random.default_rng(args.seed).choice(len(base), SUBSET_SIZE, replace=False))
    first_queries = queries[:N_QUERIES]
    print(f"\nsubsets of {SUBSET_SIZE:,}, first {N_QUERIES} queries, k={K}:")
    report_subset("first 100k", base[:SUBSET_SIZE], first_queries)
    report_subset("random 100k", base[rows], first_queries)

    official = read_ivecs(args.data_dir / SIFT_GROUNDTRUTH_FILE)
    print("\nwhere each query's official nearest neighbour lies:")
    report_neighbour_location(base, queries, official)
    print()
    report_tied_pairs(base, queries, official)


if __name__ == "__main__":
    main()
