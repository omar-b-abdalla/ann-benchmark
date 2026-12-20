"""CSV columns and result paths."""

import csv
import math
from dataclasses import replace
from pathlib import Path

import pytest

from annbench.results import CSV_COLUMNS, ResultRow, read_csv, result_paths, write_csv

BRIEF_COLUMNS = (
    "family",
    "method",
    "knob_name",
    "knob_value",
    "recall",
    "qps",
    "memory_mb",
    "train_seconds",
    "add_seconds",
    "build_seconds",
)


def make_row() -> ResultRow:
    return ResultRow(
        family="exact baseline",
        method="exact",
        knob_name="none",
        knob_value=0,
        recall=1.0,
        qps=1000.0,
        memory_mb=10.24,
        train_seconds=0.0,
        add_seconds=0.01,
        build_seconds=0.01,
        fixed_knobs="",
        serialized_mb=10.24,
        dataset="uniform",
        n=20_000,
        d=128,
        k=10,
        n_queries=200,
        search_threads=1,
        build_threads=1,
        query_mode="single",
        repeats=5,
        qps_min=900.0,
        qps_max=1100.0,
        qps_second_slowest=950.0,
        qps_second_fastest=1050.0,
        search_cpu_wall=1.0,
        train_cpu_wall=float("nan"),
        add_cpu_wall=1.0,
        params="{}",
    )


def test_brief_columns_come_first() -> None:
    assert CSV_COLUMNS[: len(BRIEF_COLUMNS)] == BRIEF_COLUMNS
    for extra in (
        "dataset",
        "n",
        "d",
        "k",
        "n_queries",
        "search_threads",
        "build_threads",
        "query_mode",
        "repeats",
        "qps_min",
        "qps_max",
        "search_cpu_wall",
        "train_cpu_wall",
        "add_cpu_wall",
        "params",
    ):
        assert extra in CSV_COLUMNS


def test_write_csv_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "x.csv"
    write_csv([make_row()], path)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["knob_name"] == "none" and rows[0]["knob_value"] == "0"


def test_result_paths_name_dataset_and_size() -> None:
    csv_path, env_path = result_paths(Path("results"), "uniform", 20_000, 128, 10)
    assert csv_path == Path("results/uniform_n20000/uniform_n20000_d128_k10.csv")
    assert env_path == Path("results/uniform_n20000/env.json")


def test_read_csv_returns_the_rows_written(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    row = make_row()
    write_csv([row], path)
    (back,) = read_csv(path)
    assert math.isnan(back.train_cpu_wall)  # the NaN written for a too-short train() survives
    # NaN never equals NaN, so compare everything else with that one field set aside.
    assert replace(back, train_cpu_wall=0.0) == replace(row, train_cpu_wall=0.0)
    assert isinstance(back.knob_value, int) and isinstance(back.qps, float)


def test_read_csv_rejects_an_older_header(tmp_path: Path) -> None:
    # The P3 layout: no fixed_knobs and no serialized_mb.
    old = [c for c in CSV_COLUMNS if c not in ("fixed_knobs", "serialized_mb")]
    path = tmp_path / "old.csv"
    path.write_text(",".join(old) + "\n")
    with pytest.raises(ValueError, match="fixed_knobs"):
        read_csv(path)
