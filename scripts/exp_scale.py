"""Scaling experiment (P6): two runs of the same dataset at a small and a large n, compared.

Runs no search: it reads the two CSVs written by `benchmark` (make fig-sift100k and
make fig-sift1m), draws both main sweeps overlaid in the style of panel (a), and prints per
method the fastest setting at the target recall at both sizes and the ratio
QPS(large n) / QPS(small n). Output goes to --out-dir (default results/scale).

Usage: uv run python scripts/exp_scale.py SMALL.csv LARGE.csv --target-recall 0.9 0.95
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from annbench.cli import add_target_recall_option
from annbench.experiment_plots import draw_scale_figure
from annbench.experiments import format_scale_table, scale_lines
from annbench.outputs import target_text
from annbench.plots import plot_rc, save_figure
from annbench.results import read_csv


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Two CSV paths, the target recalls and the output directory.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:].

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(prog="exp_scale", description=__doc__.splitlines()[0])
    parser.add_argument("small_csv", type=Path, help="results CSV at the smaller n")
    parser.add_argument("large_csv", type=Path, help="results CSV at the larger n")
    add_target_recall_option(parser, "the table and the dotted line")
    parser.add_argument("--out-dir", type=Path, default=Path("results/scale"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the scaling table and figure.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:].

    Returns:
        Process exit code, 0 on success.

    Raises:
        ValueError: If the two runs differ in dataset, d, k or number of queries, or the
            "large" run is not larger.
    """
    args = parse_args(argv)
    small, large = read_csv(args.small_csv), read_csv(args.large_csv)
    a, b = small[0], large[0]
    if (a.dataset, a.d, a.k, a.n_queries) != (b.dataset, b.d, b.k, b.n_queries) or a.n >= b.n:
        raise ValueError(f"not comparable: {a.dataset} n={a.n} vs {b.dataset} n={b.n} "
                         "(same dataset, d, k and queries needed; small n first)")  # fmt: skip

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for target_recall in args.target_recalls:
        table = format_scale_table(scale_lines(small, large, target_recall), target_recall)
        print(table)
        stem = args.out_dir / f"{a.dataset}_n{a.n}_to_n{b.n}_target{target_text(target_recall)}"
        table_path = stem.with_name(stem.name + "_summary.txt")
        table_path.write_text(table + "\n")
        with plot_rc():
            figure_paths = save_figure(draw_scale_figure(small, large, target_recall), stem)
        for path in (table_path, *figure_paths):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
