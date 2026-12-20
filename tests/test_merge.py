"""Merging identical runs (D63): medians, the recall check, the between-run noise rule."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from annbench.cli import merge_main
from annbench.merge import merge_runs
from annbench.plots import run_note
from annbench.results import MergedRow, read_csv, write_csv
from annbench.summary import format_summary, is_noisy, is_noisy_within_run, select_all


@pytest.fixture
def three_csvs(make_row, tmp_path: Path) -> list[Path]:
    """Three tiny runs of the same two points, written to CSV like `benchmark` does."""
    paths = []
    run_values = [  # (QPS nprobe 1, QPS nprobe 16, train seconds) per run
        (10_000.0, 1_000.0, 1.0),
        (12_000.0, 1_020.0, 3.0),
        (11_000.0, 990.0, 2.0),
    ]
    for run, (qps_1, qps_16, train) in enumerate(run_values, start=1):
        rows = [
            make_row(knob_value=1, recall=0.5, qps=qps_1, train_seconds=train),
            make_row(knob_value=16, recall=0.95, qps=qps_16, train_seconds=train),
        ]
        path = tmp_path / f"run{run}" / "clustered_n20000" / "clustered_n20000_d128_k10.csv"
        write_csv(rows, path)
        paths.append(path)
    return paths


def test_merge_takes_medians_and_run_extremes(three_csvs) -> None:
    merged = merge_runs([read_csv(path) for path in three_csvs])
    assert [row.knob_value for row in merged] == [1, 16]
    fast = merged[0]
    assert isinstance(fast, MergedRow)
    assert (fast.qps, fast.qps_run_min, fast.qps_run_max) == (11_000.0, 10_000.0, 12_000.0)
    assert (fast.train_seconds, fast.build_seconds) == (2.0, 2.25)  # median train + median add
    assert (fast.n_runs, fast.noisy_runs, fast.recall) == (3, 0, 0.5)


def test_between_run_rule_marks_points(three_csvs) -> None:
    fast, slow = merge_runs([read_csv(path) for path in three_csvs])
    assert is_noisy(fast)  # 12,000 / 10,000 = 1.2 > 1.10
    assert not is_noisy(slow)  # 1,020 / 990 = 1.03
    assert not is_noisy_within_run(fast)  # every run was steady inside


def test_merge_stops_when_recall_differs(three_csvs) -> None:
    runs = [read_csv(path) for path in three_csvs]
    runs[2][1] = replace(runs[2][1], recall=0.94)
    with pytest.raises(ValueError, match=r"recall differs between runs at ivf_flat nprobe=16"):
        merge_runs(runs)


def test_merge_stops_when_points_differ(three_csvs) -> None:
    runs = [read_csv(path) for path in three_csvs]
    runs[1] = runs[1][:1]
    with pytest.raises(ValueError, match="run 2 has other points"):
        merge_runs(runs)


def test_merge_needs_two_single_runs(three_csvs) -> None:
    runs = [read_csv(path) for path in three_csvs]
    with pytest.raises(ValueError, match="at least two"):
        merge_runs(runs[:1])
    with pytest.raises(ValueError, match="already a merged"):
        merge_runs([merge_runs(runs), runs[0]])


def test_merged_csv_round_trip_and_summary(three_csvs, tmp_path: Path) -> None:
    out = tmp_path / "merged" / "clustered_n20000_d128_k10.csv"
    assert merge_main([*map(str, three_csvs), "--out", str(out), "--no-figures"]) == 0
    rows = read_csv(out)
    assert all(isinstance(row, MergedRow) for row in rows)
    env = json.loads((out.parent / "env.json").read_text())
    assert len(env["merged_from"]) == 3 and "git_dirty" in env
    text = format_summary(rows, select_all(rows, 0.9), 0.9)
    assert "Hollow markers (run medians differ by more than 10% across 3 runs): 1 of 2" in text
    assert "Within-run rule (D61) flagged in at least one run: 0 of 2" in text
    assert run_note(rows).startswith("QPS and build times: median of 3 runs")


def test_merge_cli_writes_figures(three_csvs, tmp_path: Path) -> None:
    out = tmp_path / "merged" / "clustered_n20000_d128_k10.csv"
    assert merge_main([*map(str, three_csvs), "--out", str(out)]) == 0
    for target in ("0.90", "0.95"):
        assert (out.parent / f"clustered_n20000_d128_k10_target{target}.png").exists()
