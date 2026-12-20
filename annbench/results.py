"""Results: one row per (method, knob value), written as CSV next to an env.json."""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

NO_KNOB_NAME = "none"  # D26: the row of a method without a knob
NO_KNOB_VALUE = 0


@dataclass(frozen=True)
class ResultRow:
    """One CSV row. The first ten fields are the brief's columns (section 3.6), in order.

    Attributes:
        family: Method family, e.g. "partitioning".
        method: Method name, e.g. "ivf_flat".
        knob_name: Knob swept in this row, or "none".
        knob_value: Knob value, or 0 for "none".
        recall: recall@k over all queries.
        qps: Median queries per second over the timed passes.
        memory_mb: In-RAM index size in MB (10^6 bytes): serialized size plus structures
            FAISS rebuilds at load (D39).
        train_seconds: Wall time of train().
        add_seconds: Wall time of add().
        build_seconds: train_seconds + add_seconds.
        fixed_knobs: Other knobs held fixed during this sweep, e.g. "rerank_factor=10";
            empty for one-knob methods (D36).
        serialized_mb: Size of the FAISS serialization in MB, without rebuilt structures.
        dataset: Dataset name.
        n: Number of base vectors.
        d: Dimension.
        k: Neighbors per query.
        n_queries: Number of queries.
        search_threads: FAISS OpenMP threads (and Accelerate threads) during search.
        build_threads: FAISS OpenMP threads during train and add.
        query_mode: "single" or "batch".
        repeats: Number of timed repeats (each runs whole passes for >= the window, D56).
        qps_min: Slowest timed repeat, as QPS.
        qps_max: Fastest timed repeat, as QPS.
        qps_second_slowest: Second-slowest repeat, as QPS (the slowest if repeats == 1);
            used by the noise rule (D61).
        qps_second_fastest: Second-fastest repeat, as QPS (the fastest if repeats == 1).
        search_cpu_wall: CPU/wall ratio over the timed search passes.
        train_cpu_wall: CPU/wall ratio of train() (NaN if too short to measure).
        add_cpu_wall: CPU/wall ratio of add() (NaN if too short to measure).
        params: The method's fixed build parameters, as JSON.
    """

    family: str
    method: str
    knob_name: str
    knob_value: int
    recall: float
    qps: float
    memory_mb: float
    train_seconds: float
    add_seconds: float
    build_seconds: float
    fixed_knobs: str
    serialized_mb: float
    dataset: str
    n: int
    d: int
    k: int
    n_queries: int
    search_threads: int
    build_threads: int
    query_mode: str
    repeats: int
    qps_min: float
    qps_max: float
    qps_second_slowest: float
    qps_second_fastest: float
    search_cpu_wall: float
    train_cpu_wall: float
    add_cpu_wall: float
    params: str


CSV_COLUMNS: tuple[str, ...] = tuple(field.name for field in fields(ResultRow))


@dataclass(frozen=True)
class MergedRow(ResultRow):
    """One point merged from several identical runs (D63): the CSV row of `benchmark-merge`.

    The inherited fields hold: recall, identical in every run (checked); qps, train_seconds and
    add_seconds, the median over the runs; build_seconds, their sum; qps_min and qps_max, the
    extremes over all repeats of all runs; qps_second_slowest, qps_second_fastest,
    train_cpu_wall and add_cpu_wall, the median over the runs; search_cpu_wall, the lowest
    run (the worst case). Every other field is the same in all runs (checked).

    Attributes:
        n_runs: Number of runs merged.
        qps_run_min: Lowest of the run medians.
        qps_run_max: Highest of the run medians.
        noisy_runs: Runs in which the within-run rule (D61) flagged this point.
    """

    n_runs: int
    qps_run_min: float
    qps_run_max: float
    noisy_runs: int


MERGED_CSV_COLUMNS: tuple[str, ...] = tuple(field.name for field in fields(MergedRow))


def result_paths(results_dir: Path, dataset: str, n: int, d: int, k: int) -> tuple[Path, Path]:
    """Where a run's CSV and env.json go; the names identify dataset and size (brief 3.6).

    Args:
        results_dir: Top results directory (--results-dir).
        dataset: Dataset name.
        n: Number of base vectors.
        d: Dimension.
        k: Neighbors per query.

    Returns:
        (CSV path, env.json path), both inside results/<dataset>_n<n>/.
    """
    run_dir = results_dir / f"{dataset}_n{n}"
    return run_dir / f"{dataset}_n{n}_d{d}_k{k}.csv", run_dir / "env.json"


def read_csv(path: Path) -> list[ResultRow]:
    """Read a results CSV back into rows, converting each column to its field type.

    A single-run CSV gives ResultRow objects; a merged CSV (D63) gives MergedRow objects. The
    header tells which.

    Args:
        path: CSV written by write_csv.

    Returns:
        The rows, in file order.

    Raises:
        ValueError: If the header is neither CSV_COLUMNS nor MERGED_CSV_COLUMNS. A CSV from an
            older version of the harness has other columns, and reading it by name would
            silently fill or drop fields.
    """
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if header == CSV_COLUMNS:
            row_type: type[ResultRow] = ResultRow
        elif header == MERGED_CSV_COLUMNS:
            row_type = MergedRow
        else:
            missing = [name for name in CSV_COLUMNS if name not in header]
            extra = [name for name in header if name not in MERGED_CSV_COLUMNS]
            raise ValueError(
                f"{path}: columns differ from this version of the harness "
                f"(missing {missing}, unexpected {extra}); rerun the benchmark"
            )
        converters = {field.name: field.type for field in fields(row_type)}
        # float("nan") parses the "nan" that write_csv writes for too-short timings.
        return [
            row_type(**{name: converters[name](text) for name, text in record.items()})
            for record in reader
        ]


def write_csv(rows: list[ResultRow], path: Path) -> None:
    """Write the rows, replacing any existing file (D28).

    Args:
        rows: Result rows, all single-run or all merged.
        path: CSV file to write; parent directories are created.

    Raises:
        ValueError: If single-run and merged rows are mixed.
    """
    kinds = {type(row) for row in rows}
    if len(kinds) > 1:
        raise ValueError("cannot write single-run and merged rows into one CSV")
    columns = MERGED_CSV_COLUMNS if kinds == {MergedRow} else CSV_COLUMNS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
