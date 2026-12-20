"""Cell-count experiment (P6, D58): IVF-Flat, IVF+PQ and IVF+PQ+rerank at several nlist values.

Only nlist changes: the data, the queries, the ground truth and the training sample are the
same for every cell count. Each method sweeps nprobe from 1 to nlist (the re-rank factor
sweep is skipped). Writes one CSV with every row (nlist is in the params column), env.json,
a text report and the figure, all under <results-dir>/<dataset>_n<n>/nlist/.

Usage: uv run python scripts/exp_nlist.py --dataset sift1m --n 100000 --nlists 256 1024 2048
Every option of `benchmark` is accepted (--n-queries, --min-window-seconds, --seed, ...);
--methods and --nlist are ignored. `--replot CSV` runs nothing and redraws report and figure
from an existing CSV, e.g. the merge of three runs (D63).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from annbench.cli import build_parser
from annbench.threads import set_startup_threads

DEFAULT_NLISTS = (256, 1024, 2048)


def write_nlist_outputs(csv_path: Path, target_recall: float) -> list[Path]:
    """Print the report and write it and the figure next to the CSV.

    Args:
        csv_path: CSV of the nlist experiment (one run or merged).
        target_recall: Recall threshold of the report and the dotted line.

    Returns:
        The files written.
    """
    from annbench.experiment_plots import draw_nlist_figure
    from annbench.experiments import format_nlist_report
    from annbench.outputs import target_text
    from annbench.plots import plot_rc, save_figure
    from annbench.results import read_csv

    rows = read_csv(csv_path)
    report = format_nlist_report(rows, target_recall)
    print(report)
    stem = csv_path.with_name(f"{csv_path.stem}_target{target_text(target_recall)}")
    report_path = stem.with_name(stem.name + "_summary.txt")
    report_path.write_text(report + "\n")
    with plot_rc():
        return [report_path, *save_figure(draw_nlist_figure(rows, target_recall), stem)]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """The benchmark's options plus --nlists; SIFT by default.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:].

    Returns:
        Parsed arguments.
    """
    parser = build_parser()
    parser.prog = "exp_nlist"
    parser.description = __doc__.splitlines()[0]
    parser.add_argument("--nlists", type=int, nargs="+", default=list(DEFAULT_NLISTS),
                        help="cell counts to compare")  # fmt: skip
    parser.add_argument("--replot", type=Path, default=None,
                        help="redraw report and figure from this CSV; run nothing")  # fmt: skip
    parser.set_defaults(dataset="sift1m")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experiment and write CSV, env.json, report and figure.

    Args:
        argv: Arguments without the program name; None means sys.argv[1:].

    Returns:
        Process exit code, 0 on success.
    """
    args = parse_args(argv)
    if args.replot is not None:
        for target_recall in args.target_recalls:
            for path in write_nlist_outputs(args.replot, target_recall):
                print(f"wrote {path}")
        return 0
    set_startup_threads(args.threads)
    # numpy and faiss are imported only now, after the thread variables are set (D27).
    from annbench.app import build_config_from_args, print_row, spec_from_args
    from annbench.datasets import load_dataset
    from annbench.environment import collect_environment, write_env_json
    from annbench.experiments import NLIST_METHODS
    from annbench.groundtruth import load_or_compute
    from annbench.methods.registry import method_entries
    from annbench.names import MAIN_KNOB
    from annbench.results import write_csv
    from annbench.runner import RunSettings, run_method
    from annbench.sizing import too_few_points_warning

    args.methods = list(NLIST_METHODS)
    if args.train_size is None:
        args.train_size = args.n  # one sample for every cell count: the whole base (D58)
    spec = spec_from_args(args)
    dataset = load_dataset(spec, args.data_dir)
    gt, hit = load_or_compute(dataset, args.k, args.cache_dir, args.gt_memory_mb)
    n, d = dataset.base.shape
    print(f"{dataset.name}: n={n:,} d={d} n_queries={len(dataset.queries):,} k={args.k}; "
          f"ground truth {'cached' if hit else 'computed'}; train_size={spec.train_size:,}; "
          f"nlists={args.nlists}")  # fmt: skip
    settings = RunSettings(k=args.k, threads=args.threads, build_threads=args.build_threads,
                           query_mode=args.query_mode, repeats=args.repeats,
                           min_window_seconds=args.min_window_seconds)  # fmt: skip

    rows = []
    for nlist in args.nlists:
        print(f"nlist = {nlist}")
        warning = too_few_points_warning(spec.train_size, nlist)
        if warning is not None:
            print(warning)
        entries = method_entries(build_config_from_args(args, nlist))
        for method in NLIST_METHODS:
            rows.extend(run_method(entries[method], dataset, gt, settings, on_row=print_row,
                                   knob_names=(MAIN_KNOB[method],)))  # fmt: skip

    out_dir = args.results_dir / f"{dataset.name}_n{n}" / "nlist"
    stem = out_dir / f"{dataset.name}_n{n}_d{d}_k{args.k}_nlist"
    csv_path = stem.with_name(stem.name + ".csv")
    write_csv(rows, csv_path)
    run_settings = {
        "experiment": "nlist",
        "nlists": args.nlists,
        "seed": args.seed,
        "search_threads": args.threads,
        "build_threads": args.build_threads,
        "query_mode": args.query_mode,
        "repeats": args.repeats,
        "min_window_seconds": args.min_window_seconds,
        "dataset_metadata": dataset.metadata,
    }
    command = list(sys.argv) if argv is None else ["exp_nlist.py", *argv]
    write_env_json(collect_environment(command, run_settings), out_dir / "env.json")

    print(f"wrote {csv_path}\nwrote {out_dir / 'env.json'}")
    for target_recall in args.target_recalls:
        for path in write_nlist_outputs(csv_path, target_recall):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
