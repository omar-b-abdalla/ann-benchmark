"""Shared test helpers."""

from collections.abc import Callable
from dataclasses import replace

import pytest

from annbench.results import ResultRow

BASE_ROW = ResultRow(
    family="partitioning",
    method="ivf_flat",
    knob_name="nprobe",
    knob_value=1,
    recall=0.5,
    qps=1000.0,
    memory_mb=10.0,
    train_seconds=0.5,
    add_seconds=0.25,
    build_seconds=0.75,
    fixed_knobs="",
    serialized_mb=10.0,
    dataset="clustered",
    n=20_000,
    d=128,
    k=10,
    n_queries=200,
    search_threads=1,
    build_threads=1,
    query_mode="single",
    repeats=5,
    qps_min=1000.0,
    qps_max=1000.0,
    qps_second_slowest=1000.0,
    qps_second_fastest=1000.0,
    search_cpu_wall=1.0,
    train_cpu_wall=1.0,
    add_cpu_wall=1.0,
    params="{}",
)


@pytest.fixture
def make_row() -> Callable[..., ResultRow]:
    """A factory: make_row(method=..., knob_value=...) is BASE_ROW with those fields changed."""

    def factory(**changes: object) -> ResultRow:
        return replace(BASE_ROW, **changes)

    return factory
