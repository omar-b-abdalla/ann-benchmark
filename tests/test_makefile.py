"""The Makefile's merge commands parse as intended (found by the fresh-zip test in P9)."""

import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from annbench.cli import build_merge_parser

ROOT = Path(__file__).resolve().parent.parent
MERGE_PREFIX = ["uv", "run", "benchmark-merge"]


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
@pytest.mark.parametrize("target", ["fig-uniform", "fig-clustered", "fig-sift100k", "fig-nlist"])
def test_merge_line_keeps_csv_paths_and_targets_apart(target: str) -> None:
    printed = subprocess.run(["make", "-n", target, "KEEP_AWAKE="], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout  # fmt: skip
    printed = printed.replace("\\\n", " ")  # join a command continued with a backslash
    merge_lines = [line for line in printed.splitlines() if line.startswith(" ".join(MERGE_PREFIX))]
    assert len(merge_lines) == 1
    args = build_merge_parser().parse_args(shlex.split(merge_lines[0])[len(MERGE_PREFIX):])
    assert len(args.csv_paths) == 3
    assert all(str(path).endswith(".csv") for path in args.csv_paths)
    assert args.target_recalls == [0.9, 0.95]
