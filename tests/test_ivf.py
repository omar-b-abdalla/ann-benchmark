"""IVF over full vectors: nprobe sweep, exactness at nprobe = nlist, seed, memory."""

import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import compute_ground_truth
from annbench.methods.ivf import IvfFlat, IvfFlatParams, nprobe_values
from annbench.methods.registry import MethodEntry
from annbench.runner import RunSettings, run_method

D = 16


def test_nprobe_values() -> None:
    assert nprobe_values(8) == [1, 2, 4, 8]
    assert nprobe_values(1) == [1]
    assert nprobe_values(12) == [1, 2, 4, 8, 12]


def test_sweep_is_exact_at_nprobe_nlist_and_recall_rises() -> None:
    data = load_dataset(DatasetSpec("uniform", 3_000, 40, D, 0, 3_000))
    gt = compute_ground_truth(data.base, data.queries, 5)
    settings = RunSettings(k=5, threads=1, build_threads=1, query_mode="single", repeats=1)
    rows = run_method(MethodEntry(IvfFlat, IvfFlatParams(nlist=32, seed=1)), data, gt, settings)
    assert [row.knob_value for row in rows] == [1, 2, 4, 8, 16, 32]
    recalls = [row.recall for row in rows]
    assert recalls == sorted(recalls) and recalls[-1] == 1.0
    assert len({row.train_seconds for row in rows}) == 1  # one build for the whole sweep


def test_seed_controls_kmeans() -> None:
    rng = np.random.default_rng(0)
    xt = rng.random((2_000, D), dtype=np.float32)

    def centroids(seed: int) -> np.ndarray:
        method = IvfFlat(D, IvfFlatParams(nlist=16, seed=seed))
        method.train(xt)
        return method.faiss_index().quantizer.reconstruct_n(0, 16)

    assert np.array_equal(centroids(3), centroids(3))
    assert not np.array_equal(centroids(3), centroids(4))


def test_bad_nprobe_is_rejected() -> None:
    method = IvfFlat(D, IvfFlatParams(nlist=16))
    with pytest.raises(ValueError):
        method.set_knob("nprobe", 17)


def test_memory_is_vectors_ids_and_centroids() -> None:
    rng = np.random.default_rng(1)
    xb = rng.random((4_000, D), dtype=np.float32)
    method = IvfFlat(D, IvfFlatParams(nlist=16, seed=1))
    method.train(xb)
    method.add(xb)
    expected = 4_000 * (4 * D + 8) + 16 * D * 4
    measured = method.memory_bytes()
    assert expected <= measured <= expected + 1_024  # headers and list sizes
