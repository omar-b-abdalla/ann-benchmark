"""The distance-ratio diagnostic of the three 100k datasets, for report answer 1 (P8).

Output saved to docs/p8_distance_ratio.txt.

Usage:
    uv run python scripts/p8_distance_ratio.py

For each query: its mean Euclidean distance to all base vectors, divided by its distance to the
first or to the k-th nearest neighbor; the table gives the median and p10/p90 over queries
(annbench.groundtruth.distance_ratio_summary, the numbers every benchmark run prints). A ratio
near 1 means the neighbors are barely closer than an average point. Same data, queries and seed
as the report's 100k runs; the ground truth comes from the cache those runs filled.
"""

import sys
from pathlib import Path

from annbench.app import spec_from_args
from annbench.cli import build_parser
from annbench.datasets import load_dataset
from annbench.groundtruth import distance_ratio_summary, load_or_compute

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "p8_distance_ratio.txt"
DATASETS = ("uniform", "clustered", "sift1m")
N = 100_000


def main() -> None:
    """Compute the diagnostic for each dataset and save the table."""
    lines = [f"distance ratio = mean distance to all base vectors / distance to a neighbor; "
             f"n={N:,}, median [p10, p90] over queries"]  # fmt: skip
    for name in DATASETS:
        args = build_parser().parse_args(["--dataset", name, "--n", str(N)])
        data = load_dataset(spec_from_args(args), args.data_dir)
        gt, hit = load_or_compute(data, args.k, args.cache_dir, args.gt_memory_mb)
        s = distance_ratio_summary(gt)
        lines.append(
            f"{name:10s} queries {len(data.queries):,}, k={args.k}, ground truth "
            f"{'cached' if hit else 'computed'}: "
            f"1st neighbor {s['first_median']:.3f} [{s['first_p10']:.3f}, {s['first_p90']:.3f}]  "
            f"k-th neighbor {s['kth_median']:.3f} [{s['kth_p10']:.3f}, {s['kth_p90']:.3f}]"
        )
    text = "\n".join(lines) + "\n"
    print(text, end="")
    OUTPUT.write_text(text)
    print(f"saved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
