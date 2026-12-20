"""The exact scan behind AnnMethod, and one run of the runner."""

import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import compute_ground_truth
from annbench.methods.exact import ExactParams, ExactScan
from annbench.methods.registry import BuildConfig, method_entries
from annbench.runner import RunSettings, run_method


def test_exact_scan_finds_true_neighbors_and_has_no_knob() -> None:
    data = load_dataset(DatasetSpec("uniform", 2_000, 50, 16, 0, 500))
    method = ExactScan(16, ExactParams())
    method.train(data.train)
    method.add(data.base)
    ids = method.search(data.queries, 5)
    assert ids.dtype == np.int64
    assert np.array_equal(ids, compute_ground_truth(data.base, data.queries, 5).ids)
    assert method.memory_bytes() >= 2_000 * 16 * 4
    with pytest.raises(ValueError):
        ExactScan.knob_values("nprobe", ExactParams())


def test_runner_writes_one_none_row_for_exact() -> None:
    data = load_dataset(DatasetSpec("uniform", 2_000, 50, 16, 0, 500))
    gt = compute_ground_truth(data.base, data.queries, 5)
    settings = RunSettings(k=5, threads=1, build_threads=1, query_mode="single", repeats=2)
    rows = run_method(method_entries(BuildConfig(nlist=64, seed=0))["exact"], data, gt, settings)
    assert len(rows) == 1
    assert (rows[0].knob_name, rows[0].knob_value, rows[0].recall) == ("none", 0, 1.0)
    assert rows[0].build_seconds == rows[0].train_seconds + rows[0].add_seconds
