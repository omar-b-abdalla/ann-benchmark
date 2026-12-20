"""Our SIFT ground truth against the official sift_groundtruth.ivecs (P6b, read-only check).

Output saved to docs/p6b_gt_check.txt.

Usage:
    uv run python scripts/p6b_gt_check.py

The official file lists the top 100 neighbours of each query in the full 1M base. At n=1M we
compare our top-10 list with its first 10 ids. At n=100k (a subset of the base) we keep only the
official ids that lie inside our subset, in official order, and compare the first ten of those;
when fewer than 10 of the official 100 lie in the subset, the valid prefix is shorter. A list
that differs is explained by a tie when both lists hold the same multiset of distances.
"""

import glob
import sys
from pathlib import Path

import numpy as np

from annbench.app import spec_from_args
from annbench.cli import build_parser
from annbench.datasets import Dataset, load_dataset, read_ivecs
from annbench.groundtruth import load_or_compute

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "p6b_gt_check.txt"
K = 10
N_QUERIES = 1000
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def squared_distances(query: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Exact squared L2 distances in float64 (SIFT values are whole numbers, D15)."""
    diff = rows.astype(np.float64) - query.astype(np.float64)
    return np.einsum("ij,ij->i", diff, diff)


def base_rows(data: Dataset, file_rows: np.ndarray, position: dict[int, int]) -> np.ndarray:
    """Base vectors of the given SIFT file rows."""
    return data.base[[position[int(row)] for row in file_rows]]


def check(n: int, official: np.ndarray) -> None:
    """Compare our top-k lists at one base size with the official file and report."""
    args = build_parser().parse_args(["--dataset", "sift1m", "--n", str(n),
                                      "--n-queries", str(N_QUERIES)])  # fmt: skip
    data = load_dataset(spec_from_args(args), args.data_dir)
    gt, hit = load_or_compute(data, K, args.cache_dir, args.gt_memory_mb)
    report(f"n={n:,}: ground truth {'cached' if hit else 'computed'}")
    ours = data.row_ids[gt.ids]  # our neighbours as SIFT base-file rows
    theirs = official[data.query_row_ids]  # official lists of the same queries
    in_subset = np.isin(theirs, data.row_ids)
    position = {int(row): i for i, row in enumerate(data.row_ids)}
    compared = other_ids = other_order = ties = short = 0
    for i in range(len(data.queries)):
        restricted = theirs[i][in_subset[i]]
        m = min(K, len(restricted))  # all 10 at 1M
        short += m < K
        if m == 0:
            continue
        compared += 1
        a, b = ours[i, :m], restricted[:m]
        if np.array_equal(a, b):
            continue
        if set(a.tolist()) != set(b.tolist()):
            other_ids += 1
        else:
            other_order += 1
        da = squared_distances(data.queries[i], base_rows(data, a, position))
        db = squared_distances(data.queries[i], base_rows(data, b, position))
        ties += np.array_equal(np.sort(da), np.sort(db))
    report(f"  queries compared: {compared}; valid prefix shorter than {K}: {short}")
    report(f"  lists differing: {other_ids + other_order} (other ids: {other_ids}; same ids, "
           f"other order: {other_order}); explained by ties: {ties}")  # fmt: skip


def same_cache(pattern: str) -> None:
    """Report whether every cached ground-truth file matching the pattern has the same ids."""
    files = sorted(glob.glob(pattern))
    ids = [np.load(path)["ids"] for path in files]
    same = all(np.array_equal(x, ids[0]) for x in ids)
    report(f"  {len(files)} cache files {Path(pattern).name}: ids identical = {same}")


def main() -> None:
    """Run both checks and save the report."""
    official = read_ivecs(ROOT / "data" / "sift" / "sift_groundtruth.ivecs").astype(np.int64)
    report(f"official ground truth: {official.shape[0]:,} queries x top-{official.shape[1]}, "
           f"full 1M base; we compare top-{K} for {N_QUERIES:,} queries")  # fmt: skip
    for n in (100_000, 1_000_000):
        check(n, official)
    report("cached ground truth (one file per training-sample size, same base and queries):")
    for n in (100_000, 1_000_000):
        same_cache(str(ROOT / "data" / "cache" / f"gt_sift1m_n{n}_q{N_QUERIES}_k{K}_*.npz"))
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
