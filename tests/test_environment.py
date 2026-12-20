"""env.json contents."""

import json
from pathlib import Path

from annbench.environment import collect_environment, parse_power, write_env_json

REQUIRED_KEYS = (
    "command",
    "seed",
    "git_commit",
    "git_dirty",
    "cpu_model",
    "performance_cores",
    "efficiency_cores",
    "ram_bytes",
    "os",
    "python",
    "numpy_version",
    "numpy_blas",
    "thread_env",
    "faiss_version",
    "faiss_num_gpus",
    "faiss_blas_threshold",
    "search_threads",
    "build_threads",
)


def test_env_json_has_required_keys(tmp_path: Path) -> None:
    info = collect_environment(
        ["benchmark", "--n", "10"], {"seed": 0, "search_threads": 1, "build_threads": 1}
    )
    path = tmp_path / "env.json"
    write_env_json(info, path)
    loaded = json.loads(path.read_text())
    missing = [key for key in REQUIRED_KEYS if key not in loaded]
    assert not missing
    assert set(loaded["thread_env"]) == {"OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"}
    # git_dirty agrees with the "-dirty" suffix of git_commit (D65). Outside a git checkout,
    # e.g. code unpacked from code.zip, both are None.
    if loaded["git_commit"] is None:
        assert loaded["git_dirty"] is None
    else:
        assert loaded["git_dirty"] == loaded["git_commit"].endswith("-dirty")


def test_parse_power_reads_source_battery_and_low_power_mode() -> None:
    batt = (
        "Now drawing from 'Battery Power'\n"
        " -InternalBattery-0 (id=22675555)\t62%; discharging; 9:22 remaining present: true"
    )
    assert parse_power(batt, " lowpowermode         0\n") == {
        "source": "Battery Power",
        "battery_percent": 62,
        "low_power_mode": False,
    }
    assert parse_power("", "")["source"] is None
