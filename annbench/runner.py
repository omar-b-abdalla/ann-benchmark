"""Benchmark loop: build each method, sweep its knobs, time the searches, score recall."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from annbench.datasets import Dataset
from annbench.groundtruth import BYTES_PER_MB, GroundTruth
from annbench.methods.base import AnnMethod
from annbench.methods.faiss_runtime import set_omp_threads
from annbench.methods.registry import MethodEntry
from annbench.metrics import recall_at_k
from annbench.results import NO_KNOB_NAME, NO_KNOB_VALUE, ResultRow
from annbench.timing import measure_qps, time_call


@dataclass(frozen=True)
class RunSettings:
    """Run options shared by every method.

    Attributes:
        k: Neighbors per query.
        threads: FAISS OpenMP threads during search.
        build_threads: FAISS OpenMP threads during train and add.
        query_mode: "single" or "batch".
        repeats: Timed repeats per knob value.
        min_window_seconds: Shortest wall time of one timed repeat (D56); 0 means one pass.
    """

    k: int
    threads: int
    build_threads: int
    query_mode: str
    repeats: int
    min_window_seconds: float = 0.0


@dataclass(frozen=True)
class BuiltMethod:
    """A trained and filled index, with what its build cost.

    Attributes:
        method: The index, ready to search.
        params: The parameters it was built with.
        train_seconds: Wall time of train().
        train_cpu_wall: CPU time / wall time of train().
        add_seconds: Wall time of add().
        add_cpu_wall: CPU time / wall time of add().
        memory_mb: In-RAM size of the index, in MB (D39).
        serialized_mb: Serialized size of the index, in MB.
    """

    method: AnnMethod
    params: object
    train_seconds: float
    train_cpu_wall: float
    add_seconds: float
    add_cpu_wall: float
    memory_mb: float
    serialized_mb: float


def build(
    cls: type[AnnMethod], params: object, dataset: Dataset, settings: RunSettings
) -> BuiltMethod:
    """Construct, train and fill one index with the build thread count, and measure it.

    Args:
        cls: The method class.
        params: Its build parameters.
        dataset: Supplies the training sample and the base vectors.
        settings: Shared run options.

    Returns:
        The built method with its train time, add time and memory.
    """
    set_omp_threads(settings.build_threads)
    method = cls(dataset.d, params)
    train_seconds, train_cpu_wall = time_call(lambda: method.train(dataset.train))
    add_seconds, add_cpu_wall = time_call(lambda: method.add(dataset.base))
    memory_mb = method.memory_bytes() / BYTES_PER_MB
    serialized_mb = method.serialized_bytes() / BYTES_PER_MB
    set_omp_threads(settings.threads)
    return BuiltMethod(
        method,
        params,
        train_seconds,
        train_cpu_wall,
        add_seconds,
        add_cpu_wall,
        memory_mb,
        serialized_mb,
    )


def measure_row(
    built: BuiltMethod,
    knob_name: str,
    knob_value: int,
    fixed: dict[str, int],
    dataset: Dataset,
    gt: GroundTruth,
    settings: RunSettings,
) -> ResultRow:
    """Time the search of a built method at its current knob value and score its recall.

    Args:
        built: The index; any search-time knob is already set.
        knob_name: Name written to the CSV ("none" when there is no knob).
        knob_value: Value written to the CSV.
        fixed: Other knobs held fixed during this sweep (already set on the method).
        dataset: Supplies the queries.
        gt: Exact neighbors of the queries.
        settings: Shared run options.

    Returns:
        One CSV row.
    """
    cls = type(built.method)
    measurement = measure_qps(
        built.method.search,
        dataset.queries,
        settings.k,
        settings.repeats,
        settings.query_mode,
        settings.min_window_seconds,
    )
    recall = recall_at_k(measurement.ids, gt.ids)  # after timing, never inside it
    n, d = dataset.base.shape
    return ResultRow(
        family=cls.family,
        method=cls.name,
        knob_name=knob_name,
        knob_value=knob_value,
        recall=recall,
        qps=measurement.qps_median,
        memory_mb=built.memory_mb,
        train_seconds=built.train_seconds,
        add_seconds=built.add_seconds,
        build_seconds=built.train_seconds + built.add_seconds,
        fixed_knobs=",".join(f"{name}={value}" for name, value in fixed.items()),
        serialized_mb=built.serialized_mb,
        dataset=dataset.name,
        n=n,
        d=d,
        k=settings.k,
        n_queries=len(dataset.queries),
        search_threads=settings.threads,
        build_threads=settings.build_threads,
        query_mode=settings.query_mode,
        repeats=settings.repeats,
        qps_min=measurement.qps_min,
        qps_max=measurement.qps_max,
        qps_second_slowest=measurement.qps_second_slowest,
        qps_second_fastest=measurement.qps_second_fastest,
        search_cpu_wall=measurement.cpu_wall_ratio,
        train_cpu_wall=built.train_cpu_wall,
        add_cpu_wall=built.add_cpu_wall,
        params=json.dumps(asdict(built.params), sort_keys=True),
    )


def run_method(
    entry: MethodEntry,
    dataset: Dataset,
    gt: GroundTruth,
    settings: RunSettings,
    on_row: Callable[[ResultRow], None] | None = None,
    knob_names: tuple[str, ...] | None = None,
) -> list[ResultRow]:
    """Measure one method over its whole knob sweep.

    A search-time knob (nprobe) is swept on one index. A rebuild knob (LSH nbits) gets a
    new index per value, built from the entry's parameters with that one field replaced, so
    every row carries its own train time, add time and memory.

    Args:
        entry: Method class and its build parameters.
        dataset: Base, queries and training sample.
        gt: Exact neighbors of the queries.
        settings: Shared run options.
        on_row: Called with each row as soon as it is measured (progress printing).
        knob_names: Sweep only these knobs; None sweeps all of the class's knobs. The nlist
            experiment uses it to skip the re-rank factor sweep.

    Returns:
        One ResultRow per knob value.
    """
    rows: list[ResultRow] = []

    def keep(row: ResultRow) -> None:
        rows.append(row)
        if on_row is not None:
            on_row(row)

    cls = entry.cls
    unknown = set(knob_names or ()) - set(cls.knob_names)
    if unknown:
        raise ValueError(f"{cls.name} has no knob(s) {sorted(unknown)}")
    sweeps = [name for name in cls.knob_names if knob_names is None or name in knob_names]
    if cls.knob_needs_rebuild:
        for knob_name in sweeps:
            for value in cls.knob_values(knob_name, entry.params):
                params = replace(entry.params, **{knob_name: value})
                built = build(cls, params, dataset, settings)
                keep(measure_row(built, knob_name, value, {}, dataset, gt, settings))
        return rows

    built = build(cls, entry.params, dataset, settings)
    if not cls.knob_names:
        keep(measure_row(built, NO_KNOB_NAME, NO_KNOB_VALUE, {}, dataset, gt, settings))
        return rows
    for knob_name in sweeps:
        # Before each sweep, put every other knob at the value it keeps during this sweep.
        fixed = cls.fixed_knobs(knob_name, entry.params)
        for other_name, other_value in fixed.items():
            built.method.set_knob(other_name, other_value)
        for value in cls.knob_values(knob_name, entry.params):
            built.method.set_knob(knob_name, value)
            keep(measure_row(built, knob_name, value, fixed, dataset, gt, settings))
    return rows
