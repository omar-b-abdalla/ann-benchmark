"""Datasets: uniform and clustered generators, SIFT1M reader; returns base, queries, train sample.

Every array handed to the rest of the benchmark is C-contiguous float32 and read-only, so no
method can change the data that the next method sees.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from annbench.names import DATASET_NAMES

# Indices of the independent random streams (D14). The order must never change: appending a
# new stream is safe, reordering would silently change every dataset.
STREAM_MODEL = 0  # clustered: centres and projection
STREAM_BASE = 1
STREAM_QUERIES = 2
STREAM_TRAIN = 3
STREAM_METHODS = 4  # method seeds: LSH projection, k-means (D32)
N_STREAMS = 5

SIFT_MAX_BASE = 1_000_000
SIFT_MAX_QUERIES = 10_000
SIFT_BASE_FILE = "sift_base.fvecs"
SIFT_QUERY_FILE = "sift_query.fvecs"
SIFT_GROUNDTRUTH_FILE = "sift_groundtruth.ivecs"
# Name of the rule that picks SIFT base and query rows; change it whenever the rule changes.
SIFT_SUBSET_RULE = "sorted_prefix_of_seeded_permutation"

CLUSTERED_FIELDS: tuple[str, ...] = ("n_clusters", "intrinsic_dim", "noise", "center_spread")


@dataclass(frozen=True)
class DatasetSpec:
    """Every parameter that changes the data. Fields that do not apply to a dataset are None.

    Attributes:
        name: One of DATASET_NAMES.
        n: Number of base vectors.
        n_queries: Number of query vectors.
        d: Dimension. For SIFT it must equal the file's dimension (128).
        seed: Seed of all randomness (generation and training-sample selection).
        train_size: Size of the training sample drawn from the base vectors.
        n_clusters: Clustered only: number of mixture components.
        intrinsic_dim: Clustered only: dimension of the subspace the mixture lives in.
        noise: Clustered only: standard deviation of the noise added in R^d.
        center_spread: Clustered only: standard deviation of the component centres.
    """

    name: str
    n: int
    n_queries: int
    d: int
    seed: int
    train_size: int
    n_clusters: int | None = None
    intrinsic_dim: int | None = None
    noise: float | None = None
    center_spread: float | None = None

    def __post_init__(self) -> None:
        """Reject inconsistent specs early, before any data is generated."""
        if self.name not in DATASET_NAMES:
            raise ValueError(f"unknown dataset {self.name!r}; expected one of {DATASET_NAMES}")
        if min(self.n, self.n_queries, self.d, self.train_size) < 1:
            raise ValueError("n, n_queries, d and train_size must be positive")
        if self.train_size > self.n:
            raise ValueError(f"train_size={self.train_size} exceeds n={self.n}")
        clustered_values = [getattr(self, field) for field in CLUSTERED_FIELDS]
        if self.name == "clustered" and None in clustered_values:
            raise ValueError(f"clustered data needs all of {CLUSTERED_FIELDS}")
        if self.name != "clustered" and any(v is not None for v in clustered_values):
            raise ValueError(f"{CLUSTERED_FIELDS} apply only to clustered data; leave them None")


@dataclass(frozen=True)
class Dataset:
    """One benchmark dataset: base vectors, queries and the shared training sample.

    Attributes:
        name: Dataset name.
        base: Database vectors, (n, d) float32. Row i has id i: ground truth, search results
            and recall all use these positions 0..n-1.
        queries: Query vectors, (n_queries, d) float32.
        train: Training sample, (train_size, d) float32, rows drawn from base without replacement.
        row_ids: (n,) int64 source row of each base vector, for traceability only. The SIFT
            base file row; for synthetic data simply 0..n-1.
        query_row_ids: (n_queries,) int64 source row of each query; the SIFT query file row
            (needed to look up the official ground truth), 0..n_queries-1 for synthetic data.
        metadata: Every parameter that changes the data (the spec, plus subset rules and file
            identity for SIFT); JSON-serializable, used for the ground-truth cache key and
            result files.
    """

    name: str
    base: np.ndarray
    queries: np.ndarray
    train: np.ndarray
    row_ids: np.ndarray
    query_row_ids: np.ndarray
    metadata: dict[str, object]

    @property
    def d(self) -> int:
        """Dimension of the vectors."""
        return int(self.base.shape[1])


def make_streams(seed: int) -> list[np.random.Generator]:
    """Create the independent random streams of one run.

    SeedSequence.spawn derives child seeds that are statistically independent of each other,
    so how many numbers one stream consumes never affects another. That is what keeps the
    queries identical when n changes.

    Args:
        seed: The run's --seed.

    Returns:
        N_STREAMS generators, indexed by the STREAM_* constants.
    """
    children = np.random.SeedSequence(seed).spawn(N_STREAMS)
    return [np.random.default_rng(child) for child in children]


def uniform_vectors(m: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Draw m vectors uniformly from [0, 1)^d (brief, Appendix A).

    Args:
        m: Number of vectors.
        d: Dimension.
        rng: Generator to draw from.

    Returns:
        (m, d) float32 array.
    """
    return rng.random((m, d), dtype=np.float32)


def clustered_model(
    d: int, n_clusters: int, intrinsic_dim: int, center_spread: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the Gaussian-mixture model shared by base and queries (brief, Appendix A).

    Args:
        d: Ambient dimension.
        n_clusters: Number of mixture components.
        intrinsic_dim: Dimension of the latent space.
        center_spread: Standard deviation of the centres; 1.0 makes clusters overlap, so
            neighbours often cross cluster boundaries.
        rng: The model stream.

    Returns:
        centers of shape (n_clusters, intrinsic_dim) and projection of shape
        (intrinsic_dim, d), both float64.
    """
    centers = center_spread * rng.normal(size=(n_clusters, intrinsic_dim))
    # Dividing by sqrt(intrinsic_dim) keeps the projected norms independent of intrinsic_dim.
    projection = rng.normal(size=(intrinsic_dim, d)) / math.sqrt(intrinsic_dim)
    return centers, projection


def clustered_vectors(
    m: int, centers: np.ndarray, projection: np.ndarray, noise: float, rng: np.random.Generator
) -> np.ndarray:
    """Sample m points of the mixture, project them into R^d and add isotropic noise.

    Args:
        m: Number of vectors.
        centers: Mixture centres from clustered_model().
        projection: Latent-to-ambient projection from clustered_model().
        noise: Standard deviation of the noise in R^d.
        rng: The base or the query stream.

    Returns:
        (m, d) float32 array.
    """
    n_clusters, intrinsic_dim = centers.shape
    d = projection.shape[1]
    latent = centers[rng.integers(n_clusters, size=m)] + rng.normal(size=(m, intrinsic_dim))
    x = latent @ projection + noise * rng.normal(size=(m, d))
    return x.astype(np.float32)


def sample_train(base: np.ndarray, train_size: int, rng: np.random.Generator) -> np.ndarray:
    """Pick the training sample: train_size distinct base rows, chosen with the train stream.

    The row indices are sorted so the copy reads the base array front to back.

    Args:
        base: Base vectors, (n, d).
        train_size: Number of rows to pick; at most n.
        rng: The train stream.

    Returns:
        (train_size, d) array, a copy.
    """
    rows = np.sort(rng.choice(base.shape[0], size=train_size, replace=False))
    return base[rows]


def _read_vecs(path: Path, dtype: type[np.generic], n_rows: int | None) -> np.ndarray:
    """Read the TEXMEX .fvecs/.ivecs format: per row, an int32 d, then d 4-byte values.

    Args:
        path: File to read.
        dtype: np.float32 for .fvecs, np.int32 for .ivecs.
        n_rows: Number of leading rows to read; None reads the whole file.

    Returns:
        (n_rows, d) C-contiguous array of the given dtype.
    """
    d = int(np.fromfile(path, dtype="<i4", count=1)[0])
    row_bytes = 4 * (d + 1)
    file_bytes = path.stat().st_size
    if d < 1 or file_bytes % row_bytes != 0:
        raise ValueError(f"{path}: size {file_bytes} is not a multiple of row size {row_bytes}")
    rows_in_file = file_bytes // row_bytes
    if n_rows is None:
        n_rows = rows_in_file
    if n_rows > rows_in_file:
        raise ValueError(f"{path}: asked for {n_rows} rows, file has {rows_in_file}")
    raw = np.fromfile(path, dtype="<i4", count=n_rows * (d + 1)).reshape(n_rows, d + 1)
    if not np.all(raw[:, 0] == d):
        bad_row = int(np.flatnonzero(raw[:, 0] != d)[0])
        raise ValueError(f"{path}: row {bad_row} has dimension {raw[bad_row, 0]}, expected {d}")
    return np.ascontiguousarray(raw[:, 1:].view(dtype))


def read_fvecs(path: Path, n_rows: int | None = None) -> np.ndarray:
    """Read float32 vectors from a .fvecs file.

    Args:
        path: File to read.
        n_rows: Number of leading rows to read; None reads all.

    Returns:
        (n_rows, d) float32 array.
    """
    return _read_vecs(path, np.float32, n_rows)


def read_ivecs(path: Path, n_rows: int | None = None) -> np.ndarray:
    """Read int32 vectors (e.g. ground-truth ids) from a .ivecs file.

    Args:
        path: File to read.
        n_rows: Number of leading rows to read; None reads all.

    Returns:
        (n_rows, d) int32 array.
    """
    return _read_vecs(path, np.int32, n_rows)


def subset_rows(n_take: int, n_total: int, rng: np.random.Generator) -> np.ndarray:
    """Choose which file rows to use: a sorted prefix of one seeded permutation (D12, D21).

    Every n_take takes a prefix of the same permutation, so for one seed the 100k subset is
    contained in the 200k subset, and so on up to n_total, which is all rows. Sorting only
    restores file order; it does not change which rows are chosen.

    Args:
        n_take: Number of rows to choose, at most n_total.
        n_total: Number of rows in the file.
        rng: The stream that owns this choice (base or queries).

    Returns:
        (n_take,) int64 sorted row numbers.
    """
    rows = np.sort(rng.permutation(n_total)[:n_take]).astype(np.int64)
    if n_take == n_total:
        assert np.array_equal(rows, np.arange(n_total)), "the full subset must be all rows"
    return rows


def load_sift(
    data_dir: Path,
    n: int,
    n_queries: int,
    base_rng: np.random.Generator,
    query_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load seeded random subsets of the SIFT1M base vectors and queries.

    Neither file is in random order: both are ordered by source, so query block i has its
    neighbours concentrated in base region i (scripts/check_sift.py). Contiguous subsets of
    either file would therefore be unrepresentative.

    Args:
        data_dir: Directory holding sift_base.fvecs and sift_query.fvecs.
        n: Number of base vectors, at most 1,000,000.
        n_queries: Number of queries, at most 10,000.
        base_rng: The base stream, chooses the base rows.
        query_rng: The queries stream, chooses the query rows.

    Returns:
        base (n, 128) float32, queries (n_queries, 128) float32, row_ids (n,) int64 and
        query_row_ids (n_queries,) int64: the file row of each vector.
    """
    if n > SIFT_MAX_BASE:
        raise ValueError(f"SIFT1M has {SIFT_MAX_BASE:,} base vectors; --n {n:,} is too large")
    if n_queries > SIFT_MAX_QUERIES:
        raise ValueError(
            f"SIFT1M has {SIFT_MAX_QUERIES:,} queries; --n-queries {n_queries:,} is too large"
        )
    base_path = data_dir / SIFT_BASE_FILE
    query_path = data_dir / SIFT_QUERY_FILE
    for path in (base_path, query_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run scripts/download_sift.py")
    row_ids = subset_rows(n, SIFT_MAX_BASE, base_rng)
    query_row_ids = subset_rows(n_queries, SIFT_MAX_QUERIES, query_rng)
    base = read_fvecs(base_path)[row_ids]  # reads all rows, keeps the chosen ones
    queries = read_fvecs(query_path)[query_row_ids]
    return base, queries, row_ids, query_row_ids


def _file_identity(path: Path) -> list[int]:
    """Size and modification time of a file, so a replaced file changes the cache key."""
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float32 array that refuses writes."""
    array = np.ascontiguousarray(array, dtype=np.float32)
    array.setflags(write=False)
    return array


def load_dataset(spec: DatasetSpec, data_dir: Path | None = None) -> Dataset:
    """Build or load the dataset described by spec.

    Args:
        spec: What to build.
        data_dir: Directory with the SIFT files; required for SIFT, unused otherwise.

    Returns:
        The dataset, with read-only float32 arrays and its metadata.
    """
    streams = make_streams(spec.seed)
    metadata: dict[str, object] = asdict(spec)

    if spec.name == "uniform":
        base = uniform_vectors(spec.n, spec.d, streams[STREAM_BASE])
        queries = uniform_vectors(spec.n_queries, spec.d, streams[STREAM_QUERIES])
    elif spec.name == "clustered":
        # The None checks are guaranteed by DatasetSpec.__post_init__; asserts tell the type
        # checker so.
        assert spec.n_clusters is not None and spec.intrinsic_dim is not None
        assert spec.noise is not None and spec.center_spread is not None
        centers, projection = clustered_model(
            spec.d,
            spec.n_clusters,
            spec.intrinsic_dim,
            spec.center_spread,
            streams[STREAM_MODEL],
        )
        base = clustered_vectors(spec.n, centers, projection, spec.noise, streams[STREAM_BASE])
        queries = clustered_vectors(
            spec.n_queries, centers, projection, spec.noise, streams[STREAM_QUERIES]
        )
    else:
        if data_dir is None:
            raise ValueError("SIFT1M needs data_dir")
        base, queries, row_ids, query_row_ids = load_sift(
            data_dir, spec.n, spec.n_queries, streams[STREAM_BASE], streams[STREAM_QUERIES]
        )
        if base.shape[1] != spec.d:
            raise ValueError(f"SIFT vectors have d={base.shape[1]}, but --d is {spec.d}")
        # Part of the cache key: a ground truth computed under another rule never matches.
        metadata["base_subset"] = SIFT_SUBSET_RULE
        metadata["query_subset"] = SIFT_SUBSET_RULE
        metadata["files"] = {
            name: _file_identity(data_dir / name) for name in (SIFT_BASE_FILE, SIFT_QUERY_FILE)
        }

    if spec.name != "sift1m":
        row_ids = np.arange(spec.n, dtype=np.int64)
        query_row_ids = np.arange(spec.n_queries, dtype=np.int64)
    row_ids.setflags(write=False)
    query_row_ids.setflags(write=False)
    train = sample_train(base, spec.train_size, streams[STREAM_TRAIN])
    return Dataset(
        name=spec.name,
        base=_read_only(base),
        queries=_read_only(queries),
        train=_read_only(train),
        row_ids=row_ids,
        query_row_ids=query_row_ids,
        metadata=metadata,
    )
