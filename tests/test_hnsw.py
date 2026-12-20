"""HNSW: high recall at large efSearch, deterministic builds, seeded layers."""

import faiss
import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import compute_ground_truth
from annbench.methods.hnsw import EF_SEARCH_VALUES, Hnsw, HnswParams
from annbench.metrics import recall_at_k

D = 16


def built(params: HnswParams, xb: np.ndarray) -> Hnsw:
    method = Hnsw(D, params)
    method.train(xb)
    method.add(xb)
    return method


def graph(method: Hnsw) -> np.ndarray:
    return faiss.vector_to_array(method.faiss_index().hnsw.neighbors).copy()


def test_recall_reaches_099_at_large_ef_search() -> None:
    data = load_dataset(DatasetSpec("uniform", 3_000, 50, D, 0, 3_000))
    method = built(HnswParams(m=16, seed=1), data.base)
    method.set_knob("efSearch", EF_SEARCH_VALUES[-1])
    gt = compute_ground_truth(data.base, data.queries, 10)
    assert recall_at_k(method.search(data.queries, 10), gt.ids) >= 0.99


def test_two_builds_give_identical_graphs_even_with_threads() -> None:
    xb = np.random.default_rng(0).random((2_000, D), dtype=np.float32)
    faiss.omp_set_num_threads(4)
    try:
        first, second = (graph(built(HnswParams(m=8, seed=3), xb)) for _ in range(2))
    finally:
        faiss.omp_set_num_threads(1)
    assert np.array_equal(first, second)


def test_seed_changes_the_layers() -> None:
    xb = np.random.default_rng(1).random((2_000, D), dtype=np.float32)

    def levels(seed: int) -> np.ndarray:
        index = built(HnswParams(m=8, seed=seed), xb).faiss_index()
        return faiss.vector_to_array(index.hnsw.levels).copy()

    assert np.array_equal(levels(3), levels(3))
    assert not np.array_equal(levels(3), levels(4))


def test_bad_knob_raises() -> None:
    with pytest.raises(ValueError):
        Hnsw(D, HnswParams()).set_knob("nprobe", 4)
