"""IVF+PQ and IVF+PQ+rerank: errors, memory, re-ranking, and the two-sweep CSV rows."""

import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import compute_ground_truth
from annbench.methods.ivf import IvfFlat, IvfFlatParams
from annbench.methods.ivf_pq import IvfPq, IvfPqParams
from annbench.methods.ivf_pq_rerank import RERANK_FACTORS, IvfPqRerank, IvfPqRerankParams
from annbench.methods.registry import MethodEntry
from annbench.runner import RunSettings, run_method

D = 16


def data(n: int = 3_000):
    return load_dataset(DatasetSpec("clustered", n, 40, D, 0, n, 20, 4, 0.1, 1.0))


def test_m_not_dividing_d_raises() -> None:
    with pytest.raises(ValueError, match="must divide"):
        IvfPq(D, IvfPqParams(nlist=8, m=5))
    with pytest.raises(ValueError, match="must divide"):
        IvfPqRerank(D, IvfPqRerankParams(nlist=8, m=3))


def test_training_sample_under_256_points_raises() -> None:
    xt = np.random.default_rng(0).random((255, D), dtype=np.float32)
    with pytest.raises(ValueError, match="at least 256"):
        IvfPq(D, IvfPqParams(nlist=4, m=4)).train(xt)
    with pytest.raises(ValueError, match="at least 256"):
        IvfPqRerank(D, IvfPqRerankParams(nlist=4, m=4)).train(xt)


def built(cls, params, dataset):
    method = cls(D, params)
    method.train(dataset.train)
    method.add(dataset.base)
    return method


def test_memory_counts_the_precomputed_table() -> None:
    method = built(IvfPq, IvfPqParams(nlist=16, m=4, seed=1, pq_seed=2), data())
    table_bytes = 16 * 4 * 256 * 4
    assert method.rebuilt_at_load_bytes() == table_bytes
    assert method.memory_bytes() == method.serialized_bytes() + table_bytes


def test_same_seeds_give_ivf_flat_centroids() -> None:
    dataset = data()
    flat = built(IvfFlat, IvfFlatParams(nlist=16, seed=5), dataset)
    pq = built(IvfPq, IvfPqParams(nlist=16, m=4, seed=5, pq_seed=9), dataset)
    a = flat.faiss_index().quantizer.reconstruct_n(0, 16)
    b = pq.faiss_index().quantizer.reconstruct_n(0, 16)
    assert np.array_equal(a, b)


def test_rerank_factor_1_returns_the_ivf_pq_results() -> None:
    dataset = data()
    params = {"nlist": 16, "m": 4, "seed": 5, "pq_seed": 9}
    plain = built(IvfPq, IvfPqParams(**params), dataset)
    rerank = built(IvfPqRerank, IvfPqRerankParams(**params, rerank_factor=1), dataset)
    plain.set_knob("nprobe", 4)
    rerank.set_knob("nprobe", 4)
    a = plain.search(dataset.queries, 10)
    b = rerank.search(dataset.queries, 10)
    # Same 10 candidates; re-ranking may only change their order.
    assert all(set(row_a) == set(row_b) for row_a, row_b in zip(a, b, strict=True))


def test_rerank_rows_have_two_sweeps_with_fixed_knobs() -> None:
    dataset = data()
    gt = compute_ground_truth(dataset.base, dataset.queries, 10)
    settings = RunSettings(k=10, threads=1, build_threads=1, query_mode="single", repeats=1)
    params = IvfPqRerankParams(nlist=16, m=4, seed=5, pq_seed=9, rerank_factor=10,
                               rerank_nprobe=4)  # fmt: skip
    rows = run_method(MethodEntry(IvfPqRerank, params), dataset, gt, settings)
    nprobe_rows = [row for row in rows if row.knob_name == "nprobe"]
    factor_rows = [row for row in rows if row.knob_name == "rerank_factor"]
    assert [row.knob_value for row in nprobe_rows] == [1, 2, 4, 8, 16]
    assert {row.fixed_knobs for row in nprobe_rows} == {"rerank_factor=10"}
    assert [row.knob_value for row in factor_rows] == list(RERANK_FACTORS)
    assert {row.fixed_knobs for row in factor_rows} == {"nprobe=4"}
    # nprobe=4 with factor 10 is measured in both sweeps, so the recalls must agree.
    same = [r.recall for r in nprobe_rows if r.knob_value == 4]
    assert same == [r.recall for r in factor_rows if r.knob_value == 10]
    assert all(row.memory_mb > row.serialized_mb for row in rows)


def test_rows_of_one_built_index_share_build_times() -> None:
    # build_bars takes one row per built index; this makes any row a valid choice.
    dataset = data()
    gt = compute_ground_truth(dataset.base, dataset.queries, 10)
    settings = RunSettings(k=10, threads=1, build_threads=1, query_mode="single", repeats=1)
    params = IvfPqRerankParams(nlist=16, m=4, seed=5, pq_seed=9, rerank_factor=10,
                               rerank_nprobe=4)  # fmt: skip
    rows = run_method(MethodEntry(IvfPqRerank, params), dataset, gt, settings)
    assert len({(row.train_seconds, row.add_seconds) for row in rows}) == 1


def test_knob_filter_skips_the_factor_sweep() -> None:
    # The nlist experiment (D58) runs only the nprobe sweep of the re-ranked method.
    dataset = data()
    gt = compute_ground_truth(dataset.base, dataset.queries, 10)
    settings = RunSettings(k=10, threads=1, build_threads=1, query_mode="single", repeats=1)
    params = IvfPqRerankParams(nlist=16, m=4, seed=5, pq_seed=9, rerank_factor=10,
                               rerank_nprobe=4)  # fmt: skip
    entry = MethodEntry(IvfPqRerank, params)
    rows = run_method(entry, dataset, gt, settings, knob_names=("nprobe",))
    assert {row.knob_name for row in rows} == {"nprobe"}
    with pytest.raises(ValueError, match="no knob"):
        run_method(entry, dataset, gt, settings, knob_names=("efSearch",))
