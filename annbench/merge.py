"""Merge several identical runs into one table: median QPS per point (D63).

P6a showed that the same point can differ by up to 21 percent between identical runs on the
laptop, while each run looked steady inside. So every 100k figure is made from three runs:
per point, QPS is the median of the three run medians. Runs are matched point by point, and
the merge stops if the runs disagree on anything that should be identical, recall above all:
the same index searched with the same queries must find the same neighbours.
"""

import statistics
from collections.abc import Callable

from annbench.results import MergedRow, ResultRow
from annbench.summary import is_noisy_within_run

PointKey = tuple[str, str, int, str, str]

# Fields that describe what was measured. They must be equal in every run of a point.
SAME_IN_EVERY_RUN: tuple[str, ...] = (
    "family", "memory_mb", "serialized_mb", "dataset", "n", "d", "k", "n_queries",
    "search_threads", "build_threads", "query_mode", "repeats",
)  # fmt: skip


def point_key(row: ResultRow) -> PointKey:
    """What identifies a point across runs: method, knob, fixed knobs and build parameters.

    The build parameters are part of the key because the nlist experiment has the same
    method and nprobe at several cell counts.

    Args:
        row: A single-run row.

    Returns:
        (method, knob_name, knob_value, fixed_knobs, params).
    """
    return (row.method, row.knob_name, row.knob_value, row.fixed_knobs, row.params)


def _index_by_key(rows: list[ResultRow], run: int) -> dict[PointKey, ResultRow]:
    """Map each point of one run to its row; a point twice in one run is an error."""
    indexed: dict[PointKey, ResultRow] = {}
    for row in rows:
        key = point_key(row)
        if key in indexed:
            raise ValueError(f"run {run}: point {key[:4]} appears twice")
        indexed[key] = row
    return indexed


def _median(values: list[float]) -> float:
    """Median as a float (statistics.median keeps NaN if the middle value is NaN)."""
    return float(statistics.median(values))


def merge_point(rows: list[ResultRow]) -> MergedRow:
    """Merge one point measured in several runs.

    Args:
        rows: The point's row from each run, in run order.

    Returns:
        The merged row (see MergedRow for what each field holds).

    Raises:
        ValueError: If recall or a SAME_IN_EVERY_RUN field differs between the runs.
    """
    first = rows[0]
    label = f"{first.method} {first.knob_name}={first.knob_value} {first.fixed_knobs}".strip()
    recalls = [row.recall for row in rows]
    if len(set(recalls)) != 1:
        raise ValueError(f"recall differs between runs at {label}: {recalls}")
    for name in SAME_IN_EVERY_RUN:
        values = [getattr(row, name) for row in rows]
        if len(set(values)) != 1:
            raise ValueError(f"{name} differs between runs at {label}: {values}")

    def median_of(field: Callable[[ResultRow], float]) -> float:
        return _median([field(row) for row in rows])

    run_qps = [row.qps for row in rows]
    train_seconds = median_of(lambda row: row.train_seconds)
    add_seconds = median_of(lambda row: row.add_seconds)
    fields = {name: getattr(first, name) for name in first.__dataclass_fields__}
    fields.update(
        qps=_median(run_qps),
        train_seconds=train_seconds,
        add_seconds=add_seconds,
        build_seconds=train_seconds + add_seconds,
        qps_min=min(row.qps_min for row in rows),
        qps_max=max(row.qps_max for row in rows),
        qps_second_slowest=median_of(lambda row: row.qps_second_slowest),
        qps_second_fastest=median_of(lambda row: row.qps_second_fastest),
        search_cpu_wall=min(row.search_cpu_wall for row in rows),
        train_cpu_wall=median_of(lambda row: row.train_cpu_wall),
        add_cpu_wall=median_of(lambda row: row.add_cpu_wall),
    )
    return MergedRow(
        **fields,
        n_runs=len(rows),
        qps_run_min=min(run_qps),
        qps_run_max=max(run_qps),
        noisy_runs=sum(is_noisy_within_run(row) for row in rows),
    )


def merge_runs(runs: list[list[ResultRow]]) -> list[MergedRow]:
    """Merge identical runs point by point, in the row order of the first run.

    Args:
        runs: The rows of each run (single-run rows, at least two runs).

    Returns:
        One merged row per point.

    Raises:
        ValueError: If fewer than two runs are given, a run is already merged, the runs do
            not contain the same points, or a point's recall (or setup) differs between runs.
    """
    if len(runs) < 2:
        raise ValueError(f"need at least two runs to merge, got {len(runs)}")
    if any(isinstance(row, MergedRow) for rows in runs for row in rows):
        raise ValueError("an input is already a merged CSV")
    indexed = [_index_by_key(rows, run) for run, rows in enumerate(runs, start=1)]
    for run, points in enumerate(indexed[1:], start=2):
        if points.keys() != indexed[0].keys():
            only_first = sorted(indexed[0].keys() - points.keys())[:3]
            only_this = sorted(points.keys() - indexed[0].keys())[:3]
            raise ValueError(f"run {run} has other points than run 1: missing "
                             f"{[k[:3] for k in only_first]}, extra "
                             f"{[k[:3] for k in only_this]}")  # fmt: skip
    return [merge_point([points[point_key(row)] for points in indexed]) for row in runs[0]]
