"""Dataset generation, readers and the SIFT loader's limits."""

from pathlib import Path

import numpy as np
import pytest

from annbench.datasets import (
    STREAM_BASE,
    STREAM_QUERIES,
    DatasetSpec,
    load_dataset,
    load_sift,
    make_streams,
    read_fvecs,
    read_ivecs,
    sample_train,
    subset_rows,
)


def write_vecs(path: Path, rows: np.ndarray) -> None:
    """Write the TEXMEX format: per row an int32 dimension, then the row's 4-byte values."""
    n, d = rows.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = rows.view(np.int32)
    out.tofile(path)


def test_fvecs_round_trip(tmp_path: Path) -> None:
    rows = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    write_vecs(tmp_path / "x.fvecs", rows)
    assert np.array_equal(read_fvecs(tmp_path / "x.fvecs"), rows)
    assert np.array_equal(read_fvecs(tmp_path / "x.fvecs", n_rows=2), rows[:2])


def test_ivecs_round_trip(tmp_path: Path) -> None:
    rows = np.array([[5, 1, 9], [0, 2, 7]], dtype=np.int32)
    write_vecs(tmp_path / "x.ivecs", rows)
    read = read_ivecs(tmp_path / "x.ivecs")
    assert read.dtype == np.int32 and np.array_equal(read, rows)


def test_wrong_dimension_header_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.fvecs"
    write_vecs(path, np.zeros((3, 4), dtype=np.float32))
    raw = np.fromfile(path, dtype=np.int32)
    raw[5] = 5  # header of row 1 (each row is 1 + 4 ints)
    raw.tofile(path)
    with pytest.raises(ValueError, match="row 1"):
        read_fvecs(path)


def test_asking_for_too_many_rows_raises(tmp_path: Path) -> None:
    write_vecs(tmp_path / "x.fvecs", np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        read_fvecs(tmp_path / "x.fvecs", n_rows=4)


@pytest.mark.parametrize("name", ["uniform", "clustered"])
def test_queries_do_not_depend_on_n(name: str) -> None:
    extra = (
        {"n_clusters": 100, "intrinsic_dim": 16, "noise": 0.1, "center_spread": 1.0}
        if name == "clustered"
        else {}
    )
    small = load_dataset(DatasetSpec(name, 20_000, 200, 128, 0, 1_000, **extra))
    large = load_dataset(DatasetSpec(name, 40_000, 200, 128, 0, 1_000, **extra))
    assert np.array_equal(small.queries, large.queries)


def test_dataset_arrays_are_contiguous_read_only_float32() -> None:
    dataset = load_dataset(DatasetSpec("uniform", 1_000, 10, 8, 0, 200))
    for array in (dataset.base, dataset.queries, dataset.train):
        assert array.dtype == np.float32 and array.flags.c_contiguous
        assert not array.flags.writeable
    assert dataset.metadata["n_clusters"] is None


def test_train_sample_is_distinct_base_rows() -> None:
    base = np.arange(1_000, dtype=np.float32).reshape(-1, 1)  # every row is unique
    train = sample_train(base, 300, np.random.default_rng(0))
    assert len(np.unique(train)) == 300
    assert np.isin(train, base).all()


def test_spec_rejects_fields_that_do_not_apply() -> None:
    with pytest.raises(ValueError):
        DatasetSpec("uniform", 100, 10, 8, 0, 50, n_clusters=10)
    with pytest.raises(ValueError):
        DatasetSpec("clustered", 100, 10, 8, 0, 50)  # missing clustered fields
    with pytest.raises(ValueError):
        DatasetSpec("uniform", 100, 10, 8, 0, train_size=101)


def test_sift_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="base vectors"):
        load_sift(tmp_path, 1_000_001, 10, np.random.default_rng(0), np.random.default_rng(1))
    with pytest.raises(ValueError, match="queries"):
        load_sift(tmp_path, 1_000, 10_001, np.random.default_rng(0), np.random.default_rng(1))


def test_sift_subsets_are_nested() -> None:
    rows_100k = subset_rows(100_000, 1_000_000, make_streams(0)[STREAM_BASE])
    rows_200k = subset_rows(200_000, 1_000_000, make_streams(0)[STREAM_BASE])
    assert np.all(np.diff(rows_100k) > 0)  # sorted, no repeats
    assert np.isin(rows_100k, rows_200k).all()


def test_sift_full_subset_is_identity() -> None:
    rows = subset_rows(1_000_000, 1_000_000, make_streams(0)[STREAM_BASE])
    assert np.array_equal(rows, np.arange(1_000_000))


def test_sift_queries_are_nested() -> None:
    rows_1000 = subset_rows(1_000, 10_000, make_streams(0)[STREAM_QUERIES])
    rows_2000 = subset_rows(2_000, 10_000, make_streams(0)[STREAM_QUERIES])
    assert np.all(np.diff(rows_1000) > 0)
    assert np.isin(rows_1000, rows_2000).all()


def test_sift_all_queries_is_identity() -> None:
    rows = subset_rows(10_000, 10_000, make_streams(0)[STREAM_QUERIES])
    assert np.array_equal(rows, np.arange(10_000))


def test_synthetic_row_ids_are_positions() -> None:
    dataset = load_dataset(DatasetSpec("uniform", 50, 5, 4, 0, 10))
    assert np.array_equal(dataset.row_ids, np.arange(50))
    assert np.array_equal(dataset.query_row_ids, np.arange(5))
