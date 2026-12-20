"""One benchmark run: dataset, ground truth, every method, CSV, env.json, figure, summary.

Imported by cli.main() only after the thread variables are set (D27).
"""

import argparse
import time
from dataclasses import asdict

from annbench.datasets import DatasetSpec, load_dataset
from annbench.environment import collect_environment, write_env_json
from annbench.groundtruth import load_or_compute
from annbench.methods.registry import BuildConfig, method_entries
from annbench.outputs import write_outputs
from annbench.prepare import prepare
from annbench.results import ResultRow, result_paths, write_csv
from annbench.runner import RunSettings, run_method
from annbench.sizing import default_nlist, default_train_size, too_few_points_warning

CLUSTERED_CENTER_SPREAD = 1.0  # fixed, as in the brief's Appendix A (D13)


def resolve_nlist(args: argparse.Namespace) -> int:
    """The IVF cell count: --nlist if given, else the rule from n (D30).

    Args:
        args: Parsed command-line arguments.

    Returns:
        nlist.
    """
    return args.nlist if args.nlist is not None else default_nlist(args.n)


def spec_from_args(args: argparse.Namespace) -> DatasetSpec:
    """Turn parsed arguments into a DatasetSpec; clustered-only fields stay None otherwise.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The dataset specification.
    """
    train_size = args.train_size
    if train_size is None:
        train_size = default_train_size(args.n, resolve_nlist(args))
    clustered = args.dataset == "clustered"
    return DatasetSpec(
        name=args.dataset,
        n=args.n,
        n_queries=args.n_queries,
        d=args.d,
        seed=args.seed,
        train_size=train_size,
        n_clusters=args.n_clusters if clustered else None,
        intrinsic_dim=args.intrinsic_dim if clustered else None,
        noise=args.noise if clustered else None,
        center_spread=CLUSTERED_CENTER_SPREAD if clustered else None,
    )


IVF_METHODS = ("ivf_flat", "ivf_pq", "ivf_pq_rerank")
PQ_METHODS = ("ivf_pq", "ivf_pq_rerank")
RERANK_NPROBE_DIVISOR = 16  # default --rerank-nprobe = nlist / 16 (D36)


def build_config_from_args(args: argparse.Namespace, nlist: int) -> BuildConfig:
    """Collect the build settings the methods need from the parsed arguments.

    Args:
        args: Parsed command-line arguments.
        nlist: The resolved number of IVF cells.

    Returns:
        The build configuration.

    Raises:
        ValueError: If a PQ method is requested and --pq-m does not divide d. Checked here so
            the run stops before any data is generated, not after the other methods ran.
    """
    if any(name in PQ_METHODS for name in args.methods) and args.d % args.pq_m != 0:
        raise ValueError(f"--pq-m {args.pq_m} must divide d={args.d}")
    rerank_nprobe = args.rerank_nprobe
    if rerank_nprobe is None:
        rerank_nprobe = max(1, nlist // RERANK_NPROBE_DIVISOR)
    return BuildConfig(
        nlist=nlist,
        seed=args.seed,
        pq_m=args.pq_m,
        pq_nbits=args.pq_nbits,
        rerank_factor=args.rerank_factor,
        rerank_nprobe=rerank_nprobe,
        hnsw_m=args.hnsw_m,
        hnsw_ef_construction=args.hnsw_ef_construction,
    )


def print_row(row: ResultRow) -> None:
    """One line per result row while the run progresses."""
    print(
        f"  {row.method:14s} {row.knob_name}={row.knob_value:<6d} {row.fixed_knobs:16s} "
        f"recall {row.recall:.4f}  "
        f"QPS {row.qps:,.0f} [{row.qps_min:,.0f}, {row.qps_max:,.0f}]  "
        f"cpu/wall {row.search_cpu_wall:.2f}  {row.memory_mb:.1f} MB  "
        f"build {row.build_seconds:.3f} s"
    )


def run(args: argparse.Namespace, command: list[str]) -> int:
    """Run the benchmark described by the arguments.

    Args:
        args: Parsed command-line arguments.
        command: The full command line, recorded in env.json.

    Returns:
        Process exit code, 0 on success.
    """
    spec = spec_from_args(args)
    if args.prepare_only:
        prepare(spec, args.data_dir, args.k, args.cache_dir, args.gt_memory_mb)
        return 0

    nlist = resolve_nlist(args)
    config = build_config_from_args(args, nlist)
    warning = too_few_points_warning(spec.train_size, nlist)
    if warning is not None and any(name in IVF_METHODS for name in args.methods):
        print(warning)
    start = time.perf_counter()
    dataset = load_dataset(spec, args.data_dir)
    gt, hit = load_or_compute(dataset, args.k, args.cache_dir, args.gt_memory_mb)
    n, d = dataset.base.shape
    print(
        f"{dataset.name}: n={n:,} d={d} n_queries={len(dataset.queries):,} k={args.k}; "
        f"ground truth {'cached' if hit else 'computed'} ({time.perf_counter() - start:.1f} s); "
        f"nlist={nlist} train_size={spec.train_size:,}"
    )

    settings = RunSettings(
        k=args.k,
        threads=args.threads,
        build_threads=args.build_threads,
        query_mode=args.query_mode,
        repeats=args.repeats,
        min_window_seconds=args.min_window_seconds,
    )
    entries = method_entries(config)
    rows: list[ResultRow] = []
    for name in args.methods:
        if name not in entries:
            print(f"  {name:14s} skipped: not implemented yet")
            continue
        rows.extend(run_method(entries[name], dataset, gt, settings, on_row=print_row))

    csv_path, env_path = result_paths(args.results_dir, dataset.name, n, d, args.k)
    if csv_path.exists():
        # D28: one run, one env.json; results of earlier runs are not merged.
        print(f"warning: overwriting {csv_path} with the methods of this run only")
    write_csv(rows, csv_path)
    run_settings = {
        "seed": args.seed,
        "search_threads": args.threads,
        "build_threads": args.build_threads,
        "query_mode": args.query_mode,
        "repeats": args.repeats,
        "min_window_seconds": args.min_window_seconds,
        "figure_note": args.figure_note,
        "nlist": nlist,
        "build_config": asdict(config),
        "dataset_metadata": dataset.metadata,
    }
    write_env_json(collect_environment(command, run_settings), env_path)
    print(f"wrote {csv_path} and {env_path}")
    for target_recall in args.target_recalls:
        for path in write_outputs(csv_path, target_recall):  # same code as benchmark-plot
            print(f"wrote {path}")
    return 0
