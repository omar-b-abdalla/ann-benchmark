"""Timing: warm-up, repeated measurement, median, and the CPU-time / wall-time thread check.

The timed loop only calls the search function. Everything else (splitting the queries,
collecting ids, recall, storing results, garbage collection) happens outside it.
"""

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SearchFn = Callable[[np.ndarray, int], np.ndarray]  # (queries, k) -> (n_queries, k) ids
QUERY_MODES: tuple[str, ...] = ("single", "batch")
# Below this wall time a CPU/wall ratio is clock noise, so it is reported as NaN.
MIN_RATIO_SECONDS = 1e-3


@dataclass(frozen=True)
class QpsMeasurement:
    """Result of timing one search setting over the full query set.

    Attributes:
        ids: (n_queries, k) ids from the warm-up pass, for recall.
        qps_median: Median over the timed repeats of queries answered / repeat seconds.
        qps_min: Slowest repeat, as QPS.
        qps_max: Fastest repeat, as QPS.
        qps_second_slowest: Second-slowest repeat, as QPS (the slowest if only one repeat).
        qps_second_fastest: Second-fastest repeat, as QPS (the fastest if only one repeat).
        cpu_wall_ratio: Total CPU time / total wall time over the timed repeats; close to 1
            means one busy thread, above 1 means several.
        repeat_seconds: Wall time of each timed repeat.
        passes_per_repeat: Whole passes over the query set inside each repeat.
    """

    ids: np.ndarray
    qps_median: float
    qps_min: float
    qps_max: float
    qps_second_slowest: float
    qps_second_fastest: float
    cpu_wall_ratio: float
    repeat_seconds: list[float]
    passes_per_repeat: list[int]


@dataclass(frozen=True)
class QpsStats:
    """QPS of the timed repeats, summarized.

    Attributes:
        median: Median over the repeats; robust to one repeat disturbed by the OS.
        slowest: Slowest repeat.
        second_slowest: Second-slowest repeat (the slowest if only one repeat).
        second_fastest: Second-fastest repeat (the fastest if only one repeat).
        fastest: Fastest repeat.
    """

    median: float
    slowest: float
    second_slowest: float
    second_fastest: float
    fastest: float


def summarize_repeats(
    repeat_seconds: list[float], passes_per_repeat: list[int], n_queries: int
) -> QpsStats:
    """Turn repeat times into median, extreme and second-extreme QPS.

    The second-extreme values ignore one outlier on each side; the noise rule uses them (D61).

    Args:
        repeat_seconds: Wall time of each repeat.
        passes_per_repeat: Whole passes over all queries inside each repeat.
        n_queries: Queries per pass.

    Returns:
        The summary.
    """
    qps = sorted(
        passes * n_queries / seconds
        for seconds, passes in zip(repeat_seconds, passes_per_repeat, strict=True)
    )
    second = 1 if len(qps) > 1 else 0
    return QpsStats(
        median=float(np.median(qps)),
        slowest=qps[0],
        second_slowest=qps[second],
        second_fastest=qps[-1 - second],
        fastest=qps[-1],
    )


def measure_qps(
    search: SearchFn,
    queries: np.ndarray,
    k: int,
    repeats: int = 5,
    mode: str = "single",
    min_window_seconds: float = 0.0,
    wall_clock: Callable[[], float] = time.perf_counter,
    cpu_clock: Callable[[], float] = time.process_time,
) -> QpsMeasurement:
    """Time a search function over the whole query set (D22: single mode is the default).

    One untimed warm-up pass fills caches, triggers any lazy set-up inside the index, and
    yields the ids used for recall. Then `repeats` repeats are timed. Each repeat runs whole
    passes over the query set until at least `min_window_seconds` have gone by (D56), so a
    short pause of the machine is a small share of the repeat. With a window of 0, a repeat
    is exactly one pass.

    Args:
        search: Function (queries, k) -> ids; e.g. a method's bound search.
        queries: (n_queries, d) float32 queries.
        k: Neighbors per query.
        repeats: Number of timed repeats.
        mode: "single" calls search once per query; "batch" once with all queries.
        min_window_seconds: Shortest wall time of one repeat.
        wall_clock: Wall clock in seconds; replaced by a fake clock in tests.
        cpu_clock: Process CPU clock in seconds; replaced by a fake clock in tests.

    Returns:
        The warm-up ids and the QPS statistics of the timed repeats.
    """
    if mode not in QUERY_MODES:
        raise ValueError(f"mode must be one of {QUERY_MODES}, got {mode!r}")
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    if min_window_seconds < 0:
        raise ValueError(f"min_window_seconds must be >= 0, got {min_window_seconds}")

    # Built once, before any clock is read: row slices are views, so no data is copied.
    if mode == "single":
        batches = [queries[i : i + 1] for i in range(len(queries))]
    else:
        batches = [queries]

    ids = np.vstack([search(batch, k) for batch in batches])  # warm-up pass, untimed

    repeat_seconds: list[float] = []
    passes_per_repeat: list[int] = []
    total_cpu_seconds = 0.0
    gc_was_enabled = gc.isenabled()
    gc.disable()  # as timeit does: a collection must not land inside a timed repeat
    try:
        for _ in range(repeats):
            cpu_start = cpu_clock()
            wall_start = wall_clock()
            passes = 0
            # The clock is read only between whole passes, so every query of a pass counts
            # and the loop adds one clock read per pass, not per query.
            while True:
                for batch in batches:
                    search(batch, k)
                passes += 1
                wall_stop = wall_clock()
                if wall_stop - wall_start >= min_window_seconds:
                    break
            cpu_stop = cpu_clock()
            repeat_seconds.append(wall_stop - wall_start)
            passes_per_repeat.append(passes)
            total_cpu_seconds += cpu_stop - cpu_start
    finally:
        if gc_was_enabled:
            gc.enable()

    stats = summarize_repeats(repeat_seconds, passes_per_repeat, len(queries))
    return QpsMeasurement(
        ids=ids,
        qps_median=stats.median,
        qps_min=stats.slowest,
        qps_max=stats.fastest,
        qps_second_slowest=stats.second_slowest,
        qps_second_fastest=stats.second_fastest,
        cpu_wall_ratio=total_cpu_seconds / sum(repeat_seconds),
        repeat_seconds=repeat_seconds,
        passes_per_repeat=passes_per_repeat,
    )


def time_call(fn: Callable[[], None]) -> tuple[float, float]:
    """Time one call (train or add) with wall time and its CPU/wall ratio.

    Garbage collection stays on: builds allocate a lot, and a build is timed once, not as a
    fine-grained per-query cost.

    Args:
        fn: The call to time.

    Returns:
        (wall seconds, CPU/wall ratio); the ratio is NaN for calls under MIN_RATIO_SECONDS.
    """
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    fn()
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    ratio = cpu_seconds / wall_seconds if wall_seconds >= MIN_RATIO_SECONDS else math.nan
    return wall_seconds, ratio
