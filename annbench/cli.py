"""Command-line entry points: benchmark, benchmark-plot and benchmark-merge.

This module must not import numpy or faiss, directly or through another annbench module:
thread counts are set from the parsed arguments, and Accelerate reads its thread count only
once, when numpy or faiss is first imported (D27). tests/test_import_order.py checks this.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from annbench.names import DATASET_NAMES, DEFAULT_METHODS, METHOD_NAMES
from annbench.sizing import TRAIN_POINTS_PER_CENTROID
from annbench.threads import set_startup_threads

QUERY_MODES: tuple[str, ...] = ("single", "batch")  # same as annbench.timing.QUERY_MODES
# Every run writes a summary and figure per target, so no target's files go stale (D69).
DEFAULT_TARGET_RECALLS: tuple[float, ...] = (0.9, 0.95)


def add_target_recall_option(parser: argparse.ArgumentParser, used_for: str) -> None:
    """Add --target-recall: one or more recalls, each giving its own summary and figure.

    Args:
        parser: Parser to extend; the values land in args.target_recalls.
        used_for: What the recall selects, for the help text.
    """
    parser.add_argument(
        "--target-recall",
        dest="target_recalls",
        type=float,
        nargs="+",
        default=list(DEFAULT_TARGET_RECALLS),
        help=f"recalls used for {used_for}; one set of files per value",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the benchmark.

    Defaults follow the brief: uniform data, 100k x 128-d, k=10, 1,000 queries, target
    recalls 0.9 and 0.95 (D69), single-threaded search, one query per call (D22). nlist and the
    training size follow the rules in annbench.sizing unless given.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="benchmark",
        description="Benchmark approximate nearest neighbor indexes: recall, QPS, memory, "
        "build time.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="uniform", help="dataset")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/sift"), help="directory with SIFT1M files"
    )
    parser.add_argument("--n", type=int, default=100_000, help="number of database vectors")
    parser.add_argument("--n-queries", type=int, default=1_000, help="number of queries")
    parser.add_argument("--d", type=int, default=128, help="dimension (synthetic data only)")
    parser.add_argument("--k", type=int, default=10, help="neighbors per query (recall@k)")
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help=f"training-sample size, shared by every method; default "
        f"min(n, {TRAIN_POINTS_PER_CENTROID} x nlist)",
    )
    parser.add_argument(
        "--nlist",
        type=int,
        default=None,
        help="IVF cells; default 4 x sqrt(n) rounded to a power of two, at most n/39",
    )
    parser.add_argument("--pq-m", type=int, default=16, help="PQ sub-quantizers; must divide d")
    parser.add_argument("--pq-nbits", type=int, default=8, help="bits per PQ sub-quantizer code")
    parser.add_argument(
        "--rerank-factor",
        type=int,
        default=10,
        help="IVF+PQ+rerank: candidates = factor x k during the nprobe sweep",
    )
    parser.add_argument(
        "--rerank-nprobe",
        type=int,
        default=None,
        help="IVF+PQ+rerank: nprobe during the re-rank factor sweep; default nlist/16",
    )
    parser.add_argument(
        "--hnsw-m", type=int, default=32, help="HNSW links per node (2M on layer 0)"
    )
    parser.add_argument(
        "--hnsw-ef-construction",
        type=int,
        default=200,
        help="HNSW candidate list while building (D42)",
    )
    parser.add_argument("--n-clusters", type=int, default=100, help="clustered: components")
    parser.add_argument("--intrinsic-dim", type=int, default=16, help="clustered: latent dimension")
    parser.add_argument("--noise", type=float, default=0.1, help="clustered: noise std in R^d")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_NAMES,
        default=list(DEFAULT_METHODS),
        help="methods to run (default: all but lsh_uncentred)",
    )
    add_target_recall_option(parser, "the summary and panel (c)")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="search threads; also fixes Accelerate's (BLAS) threads for the whole run",
    )
    parser.add_argument(
        "--build-threads", type=int, default=1, help="FAISS threads during train and add"
    )
    parser.add_argument(
        "--query-mode",
        choices=QUERY_MODES,
        default="single",
        help="single: one query per search call (reported QPS); batch: all queries in one call",
    )
    parser.add_argument("--repeats", type=int, default=5, help="timed repeats per knob value")
    parser.add_argument(
        "--min-window-seconds",
        type=float,
        default=0.2,
        help="each timed repeat runs whole passes over the queries for at least this long",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for all randomness")
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results"), help="output directory"
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/cache"), help="ground-truth cache"
    )
    parser.add_argument(
        "--gt-memory-mb",
        type=float,
        default=256.0,
        help="memory budget of the ground-truth distance block only, in MB; the float64 "
        "copy of the base vectors (8 x n x d bytes) comes on top",
    )
    parser.add_argument(
        "--figure-note",
        default=None,
        help="extra line under the figure, stored in env.json (e.g. that a run is single)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="build the dataset and its ground truth, print a report, and stop",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments, fix the thread counts, then run.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:]. Tests pass a list.

    Returns:
        Process exit code, 0 on success.
    """
    args = build_parser().parse_args(argv)
    set_startup_threads(args.threads)
    # Imported only now, after the thread variables are set: this is the first import of
    # numpy and faiss in the process.
    from annbench.app import run

    command = list(sys.argv) if argv is None else ["benchmark", *argv]
    return run(args, command)


def build_plot_parser() -> argparse.ArgumentParser:
    """Build the argument parser of benchmark-plot.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="benchmark-plot",
        description="Redraw the figure and the summary of an existing results CSV, without "
        "running any search.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("csv_path", type=Path, help="results CSV written by benchmark")
    add_target_recall_option(parser, "panel (c) and summary")
    return parser


def plot_main(argv: Sequence[str] | None = None) -> int:
    """Regenerate figure, factor figure and summary from a results CSV.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:].

    Returns:
        Process exit code, 0 on success.
    """
    args = build_plot_parser().parse_args(argv)
    # Imported here so that importing this module never loads numpy (see the module note).
    from annbench.outputs import write_outputs

    for target_recall in args.target_recalls:
        for path in write_outputs(args.csv_path, target_recall):
            print(f"wrote {path}")
    return 0


def build_merge_parser() -> argparse.ArgumentParser:
    """Build the argument parser of benchmark-merge.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="benchmark-merge",
        description="Merge identical runs: per point, QPS = median of the run medians (D63).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("csv_paths", type=Path, nargs="+", help="results CSV of each run")
    parser.add_argument("--out", type=Path, required=True, help="merged CSV to write")
    add_target_recall_option(parser, "panel (c) and summary")
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="write only the merged CSV and env.json (the nlist experiment draws its own)",
    )
    return parser


def merge_main(argv: Sequence[str] | None = None) -> int:
    """Merge run CSVs into one CSV with an env.json listing the runs; then draw it.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:].

    Returns:
        Process exit code, 0 on success.
    """
    args = build_merge_parser().parse_args(argv)
    # Imported here so that importing this module never loads numpy (see the module note).
    import json

    from annbench.environment import collect_environment, write_env_json
    from annbench.merge import merge_runs
    from annbench.outputs import write_outputs
    from annbench.results import read_csv, write_csv

    merged = merge_runs([read_csv(path) for path in args.csv_paths])
    write_csv(merged, args.out)
    runs = []
    for path in args.csv_paths:
        env_path = path.parent / "env.json"
        runs.append(json.loads(env_path.read_text()) if env_path.exists() else None)
    command = list(sys.argv) if argv is None else ["benchmark-merge", *map(str, argv)]
    settings = {"merged_from": [str(path) for path in args.csv_paths], "runs": runs}
    env_path = args.out.parent / "env.json"
    write_env_json(collect_environment(command, settings), env_path)
    print(f"merged {len(args.csv_paths)} runs, {len(merged)} points: wrote {args.out} and "
          f"{env_path}")  # fmt: skip
    if not args.no_figures:
        for target_recall in args.target_recalls:
            for path in write_outputs(args.out, target_recall):
                print(f"wrote {path}")
    return 0
