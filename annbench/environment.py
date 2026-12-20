"""Environment record: hardware, OS, Python and library versions written with each result."""

import json
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np

from annbench.methods.faiss_runtime import runtime_info
from annbench.threads import startup_thread_env

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(command: list[str]) -> str | None:
    """Run a short command and return its stripped output, or None if it fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _sysctl_int(name: str) -> int | None:
    """Read an integer sysctl value (macOS); None elsewhere."""
    value = _run(["sysctl", "-n", name])
    return int(value) if value and value.isdigit() else None


def _cpu_model() -> str:
    """CPU model: sysctl on macOS, /proc/cpuinfo on Linux (Ibex)."""
    model = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    if model:
        return model
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _ram_bytes() -> int:
    """Physical memory in bytes; works on macOS and Linux."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _numpy_blas() -> str:
    """Name of the BLAS numpy was built against (e.g. "accelerate", "scipy-openblas")."""
    config = np.show_config(mode="dicts")
    return str(config["Build Dependencies"]["blas"]["name"])


def _git_commit() -> str | None:
    """Current commit, with "-dirty" when tracked files have uncommitted changes."""
    commit = _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    if commit is None:
        return None
    changes = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"])
    return commit + ("-dirty" if changes else "")


def parse_power(batt: str, settings: str) -> dict[str, object]:
    """Read the power source, battery level and Low Power Mode from pmset output (macOS).

    Args:
        batt: Output of `pmset -g batt`, e.g. "Now drawing from 'Battery Power' ... 62%;".
        settings: Output of `pmset -g`, which has a "lowpowermode 0" line.

    Returns:
        {"source", "battery_percent", "low_power_mode"}; a field is None when not found.
    """
    source = re.search(r"drawing from '([^']+)'", batt)
    percent = re.search(r"(\d+)%", batt)
    low_power = re.search(r"lowpowermode\s+(\d)", settings)
    return {
        "source": source.group(1) if source else None,
        "battery_percent": int(percent.group(1)) if percent else None,
        "low_power_mode": bool(int(low_power.group(1))) if low_power else None,
    }


def _power() -> dict[str, object] | None:
    """Power state at the time of the run; None where pmset does not exist (Linux, Ibex).

    Battery power and Low Power Mode can lower the clock, so they belong with the timings.
    """
    batt = _run(["pmset", "-g", "batt"])
    if batt is None:
        return None
    return parse_power(batt, _run(["pmset", "-g"]) or "")


def collect_environment(command: list[str], run_settings: dict[str, object]) -> dict[str, object]:
    """Gather everything needed to reproduce and interpret a run (brief 3.5).

    Args:
        command: The full command line.
        run_settings: Seed, thread counts, query mode, repeats and similar run options.

    Returns:
        A JSON-serializable dictionary.
    """
    commit = _git_commit()
    return {
        "command": command,
        **run_settings,
        "git_commit": commit,
        # True when tracked files had uncommitted changes (D65); None outside a git checkout.
        "git_dirty": commit.endswith("-dirty") if commit is not None else None,
        "cpu_model": _cpu_model(),
        "performance_cores": _sysctl_int("hw.perflevel0.physicalcpu"),
        "efficiency_cores": _sysctl_int("hw.perflevel1.physicalcpu"),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": _ram_bytes(),
        "power": _power(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy_version": np.__version__,
        "numpy_blas": _numpy_blas(),
        "thread_env": startup_thread_env(),
        **runtime_info(),
    }


def write_env_json(info: dict[str, object], path: Path) -> None:
    """Write the environment record as indented JSON.

    Args:
        info: From collect_environment().
        path: File to write; parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=str) + "\n")
