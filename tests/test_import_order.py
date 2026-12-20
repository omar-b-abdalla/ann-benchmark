"""Thread variables must be set before numpy or faiss loads (D27)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from annbench.threads import set_startup_threads


def run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Run code in a fresh interpreter, where numpy has not been imported yet."""
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=300
    )


def test_cli_module_does_not_import_numpy_or_faiss() -> None:
    out = run_python(
        "import sys, annbench.cli; print([m for m in ('numpy', 'faiss') if m in sys.modules])"
    )
    assert out.stdout.strip() == "[]"


def test_set_startup_threads_refuses_after_numpy() -> None:
    # pytest has already imported numpy in this process.
    with pytest.raises(RuntimeError):
        set_startup_threads(1)


def test_main_end_to_end_in_fresh_interpreter(tmp_path: Path) -> None:
    args = [
        "--methods",
        "exact",
        "--n",
        "2000",
        "--n-queries",
        "50",
        "--repeats",
        "2",
        "--results-dir",
        str(tmp_path / "results"),
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    run_python(f"import sys; from annbench.cli import main; sys.exit(main({args!r}))")
    run_dir = tmp_path / "results" / "uniform_n2000"
    with (run_dir / "uniform_n2000_d128_k10.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and float(rows[0]["recall"]) == 1.0
    env = json.loads((run_dir / "env.json").read_text())
    assert env["thread_env"] == {"OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}


def test_plotting_modules_do_not_import_faiss() -> None:
    out = run_python(
        "import sys, annbench.style, annbench.summary, annbench.plots, annbench.outputs; "
        "print('faiss' in sys.modules)"
    )
    assert out.stdout.strip() == "False"


def test_benchmark_plot_end_to_end(tmp_path: Path) -> None:
    run_dir = tmp_path / "results" / "uniform_n2000"
    args = ["--methods", "exact", "--n", "2000", "--n-queries", "50", "--repeats", "2",
            "--results-dir", str(tmp_path / "results"), "--cache-dir", str(tmp_path / "cache")]
    run_python(f"import sys; from annbench.cli import main; sys.exit(main({args!r}))")
    csv_path = run_dir / "uniform_n2000_d128_k10.csv"
    for target in ("0.90", "0.95"):  # the run writes every default target (D69)
        assert (run_dir / f"uniform_n2000_d128_k10_target{target}_summary.txt").exists()
    plot_args = [str(csv_path), "--target-recall", "0.95"]
    out = run_python(
        f"import sys; from annbench.cli import plot_main; sys.exit(plot_main({plot_args!r}))"
    )
    assert "Exact" in out.stdout
    assert (run_dir / "uniform_n2000_d128_k10_target0.95.pdf").exists()
