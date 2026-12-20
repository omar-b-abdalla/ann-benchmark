"""LSH: codes, centring, seed, the rebuild sweep and memory."""

import faiss
import numpy as np
import pytest

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import compute_ground_truth
from annbench.methods.lsh import LSH_NBITS, Lsh, LshParams, LshUncentred
from annbench.methods.registry import MethodEntry
from annbench.metrics import recall_at_k
from annbench.runner import RunSettings, run_method

D = 16


def projection(method: Lsh) -> np.ndarray:
    return faiss.vector_to_array(method._lsh.rrot.A).copy()


def built(params: LshParams, xt: np.ndarray, xb: np.ndarray) -> Lsh:
    method = Lsh(D, params)
    method.train(xt)
    method.add(xb)
    return method


def test_seed_controls_the_projection() -> None:
    a, b, c = (Lsh(D, LshParams(nbits=64, seed=s)) for s in (1, 1, 2))
    assert np.array_equal(projection(a), projection(b))
    assert not np.array_equal(projection(a), projection(c))


def test_centring_learns_the_training_mean() -> None:
    rng = np.random.default_rng(0)
    xt = rng.random((500, D), dtype=np.float32) + 3.0
    method = built(LshParams(nbits=32, seed=1), xt, xt)
    mean = faiss.vector_to_array(method._centering.mean)
    assert np.allclose(mean, xt.mean(axis=0), atol=1e-5)


def test_centring_matches_subtracting_the_mean_by_hand() -> None:
    rng = np.random.default_rng(1)
    xb = rng.random((2_000, D), dtype=np.float32)
    mean = xb.mean(axis=0, dtype=np.float64).astype(np.float32)
    centred = built(LshParams(nbits=64, seed=3), xb, xb)
    by_hand = built(LshParams(nbits=64, seed=3, centre=False), xb - mean, xb - mean)
    same = centred.search(xb[:50], 5) == by_hand.search(xb[:50] - mean, 5)
    assert same.mean() > 0.95  # float32 rounding of the mean may flip a near-zero bit


def test_identical_vector_is_found_first_and_ids_are_int64() -> None:
    rng = np.random.default_rng(2)
    xb = rng.standard_normal((1_000, D)).astype(np.float32)
    ids = built(LshParams(nbits=128, seed=4), xb, xb).search(xb[:20], 1)
    assert ids.dtype == np.int64
    assert np.array_equal(ids[:, 0], np.arange(20))


def test_no_search_time_knob() -> None:
    with pytest.raises(ValueError):
        Lsh(D, LshParams()).set_knob("nbits", 64)
    assert Lsh.knob_values("nbits", LshParams()) == list(LSH_NBITS)


def test_memory_is_codes_plus_projection_plus_mean() -> None:
    rng = np.random.default_rng(3)
    xb = rng.random((4_000, D), dtype=np.float32)
    nbits = 256
    expected = 4_000 * nbits // 8 + nbits * D * 4 + D * 4
    measured = built(LshParams(nbits=nbits, seed=1), xb, xb).memory_bytes()
    assert expected <= measured <= expected + 512  # plus headers of a few hundred bytes


def test_runner_rebuilds_per_nbits() -> None:
    data = load_dataset(DatasetSpec("uniform", 2_000, 30, D, 0, 500))
    gt = compute_ground_truth(data.base, data.queries, 5)
    settings = RunSettings(k=5, threads=1, build_threads=1, query_mode="single", repeats=1)
    rows = run_method(MethodEntry(Lsh, LshParams(seed=7)), data, gt, settings)
    assert [row.knob_value for row in rows] == list(LSH_NBITS)
    assert len({row.memory_mb for row in rows}) == len(LSH_NBITS)  # one build per value
    assert all('"nbits": ' + str(row.knob_value) in row.params for row in rows)
    assert rows[-1].recall > rows[0].recall
    assert recall_at_k(np.full((30, 5), -1, dtype=np.int64), gt.ids) == 0.0


def test_uncentred_class_refuses_centred_params() -> None:
    with pytest.raises(ValueError, match="centre=False"):
        LshUncentred(8, LshParams(seed=0))


@pytest.mark.parametrize("centre", [True, False])
def test_chunked_add_gives_the_same_codes_as_one_add(centre: bool) -> None:
    # 1,000 rows in chunks of 300: four add calls, the last one short (100 rows).
    rng = np.random.default_rng(5)
    xb = rng.random((1_000, D), dtype=np.float32)
    params = LshParams(nbits=128, seed=2, centre=centre)
    chunked, one_shot = (Lsh(D, params) for _ in range(2))
    for method in (chunked, one_shot):
        method.train(xb)
    chunked.add(xb, chunk_rows=300)
    one_shot.add(xb, chunk_rows=xb.shape[0])
    assert chunked._lsh.ntotal == one_shot._lsh.ntotal == 1_000
    codes = [faiss.vector_to_array(m._lsh.codes) for m in (chunked, one_shot)]
    assert np.array_equal(codes[0], codes[1])
    # Ids follow the order added: each base vector finds itself, also in the last chunk.
    assert np.array_equal(chunked.search(xb[[0, 299, 300, 999]], 1)[:, 0], [0, 299, 300, 999])
