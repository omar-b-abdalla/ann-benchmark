"""app.run: nlist and train size in the summary, and the overwrite warning (D28, D30)."""

import csv
import json
from pathlib import Path

import pytest

from annbench.app import run, spec_from_args
from annbench.cli import build_parser


def args_for(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--n", "2000", "--n-queries", "20", "--d", "16", "--repeats", "1",
        "--min-window-seconds", "0",
        "--results-dir", str(tmp_path / "results"), "--cache-dir", str(tmp_path / "cache"),
        *extra,
    ]  # fmt: skip


def test_train_size_follows_nlist(tmp_path: Path) -> None:
    parser = build_parser()
    assert spec_from_args(parser.parse_args(args_for(tmp_path))).train_size == 2_000
    spec = spec_from_args(parser.parse_args(args_for(tmp_path, "--n", "100000")))
    assert spec.train_size == 65_536
    explicit = parser.parse_args(args_for(tmp_path, "--train-size", "700"))
    assert spec_from_args(explicit).train_size == 700


def test_run_prints_nlist_warns_and_overwrites(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = args_for(tmp_path, "--methods", "exact", "ivf_flat", "--nlist", "64")
    run(build_parser().parse_args(argv), ["benchmark", *argv])
    first = capsys.readouterr().out
    assert "nlist=64" in first and "per cell, below the 39" in first
    assert "overwriting" not in first

    run(build_parser().parse_args(argv), ["benchmark", *argv])
    assert "warning: overwriting" in capsys.readouterr().out

    run_dir = tmp_path / "results" / "uniform_n2000"
    with (run_dir / "uniform_n2000_d16_k10.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    ivf_rows = [row for row in rows if row["method"] == "ivf_flat"]
    assert [int(row["knob_value"]) for row in ivf_rows] == [1, 2, 4, 8, 16, 32, 64]
    assert json.loads(ivf_rows[0]["params"])["nlist"] == 64
    assert float(ivf_rows[-1]["recall"]) == 1.0
    assert json.loads((run_dir / "env.json").read_text())["nlist"] == 64


def test_all_six_methods_run_end_to_end(tmp_path: Path) -> None:
    argv = args_for(tmp_path, "--n", "3000", "--nlist", "16", "--pq-m", "4", "--hnsw-m", "8")
    run(build_parser().parse_args(argv), ["benchmark", *argv])
    path = tmp_path / "results" / "uniform_n3000" / "uniform_n3000_d16_k10.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["method"] for row in rows} == {
        "exact", "lsh", "ivf_flat", "ivf_pq", "ivf_pq_rerank", "hnsw",
    }  # fmt: skip
    factor_rows = [r for r in rows if r["knob_name"] == "rerank_factor"]
    assert {r["fixed_knobs"] for r in factor_rows} == {"nprobe=1"}  # 16 // 16


def test_pq_m_not_dividing_d_stops_before_any_work(tmp_path: Path) -> None:
    argv = args_for(tmp_path, "--methods", "ivf_pq", "--pq-m", "5")
    with pytest.raises(ValueError, match="must divide"):
        run(build_parser().parse_args(argv), ["benchmark", *argv])
    assert not (tmp_path / "results").exists()


def test_uncentred_lsh_runs_only_when_named(tmp_path: Path) -> None:
    argv = args_for(tmp_path, "--methods", "lsh", "lsh_uncentred")
    run(build_parser().parse_args(argv), ["benchmark", *argv])
    path = tmp_path / "results" / "uniform_n2000" / "uniform_n2000_d16_k10.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["method"] for row in rows} == {"lsh", "lsh_uncentred"}
    centre = {row["method"]: '"centre": true' in row["params"] for row in rows}
    assert centre == {"lsh": True, "lsh_uncentred": False}
    assert "lsh_uncentred" not in build_parser().parse_args([]).methods  # not a default


def test_target_recall_takes_one_or_more_values(tmp_path: Path) -> None:
    parser = build_parser()
    assert parser.parse_args(args_for(tmp_path)).target_recalls == [0.9, 0.95]
    one = parser.parse_args(args_for(tmp_path, "--target-recall", "0.8"))
    assert one.target_recalls == [0.8]
