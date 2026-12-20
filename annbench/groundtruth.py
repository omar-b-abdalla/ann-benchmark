"""Exact k-nearest-neighbor ground truth, computed with our own numpy code (never FAISS).

Distances are squared L2 in float64 (D15). Queries are processed in chunks so that one
(chunk, n) distance block stays under a memory budget. The same blocks also give the
distance-ratio diagnostic, so it costs no extra pass over the data.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from annbench.datasets import Dataset

# Bump whenever the algorithm or the stored arrays change, so old cache files are never used.
GT_VERSION = 1
BYTES_PER_FLOAT64 = 8
BYTES_PER_MB = 1_000_000


@dataclass(frozen=True)
class GroundTruth:
    """Exact neighbors of every query, plus what the diagnostic needs.

    Attributes:
        ids: (n_queries, k) int64 neighbor ids, nearest first; ties broken by lower id.
        sq_distances: (n_queries, k) float64 squared L2 distances matching ids.
        n_ties: Queries where more than k ids lie within the k-th distance, i.e. where a
            different but equally correct top-k exists.
        mean_distances: (n_queries,) float64 mean L2 (not squared) distance to all base vectors.
    """

    ids: np.ndarray
    sq_distances: np.ndarray
    n_ties: int
    mean_distances: np.ndarray


def squared_distance_block(
    queries64: np.ndarray, base64: np.ndarray, base_sq_norms: np.ndarray
) -> np.ndarray:
    """Squared L2 distances from a chunk of queries to every base vector.

    Uses ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2, so the work is one matrix product. All
    updates are in place, so the only large allocation is the block itself. Rounding can make
    a tiny true distance slightly negative; those values are clamped to 0.

    Args:
        queries64: (chunk, d) float64 queries.
        base64: (n, d) float64 base vectors.
        base_sq_norms: (n,) float64 squared norms of base64, computed once by the caller.

    Returns:
        (chunk, n) float64 block; entry [i, j] is the squared distance of query i to vector j.
    """
    query_sq_norms = np.einsum("ij,ij->i", queries64, queries64)
    block = queries64 @ base64.T  # the one new (chunk, n) array
    block *= -2.0
    block += base_sq_norms[np.newaxis, :]
    block += query_sq_norms[:, np.newaxis]
    np.maximum(block, 0.0, out=block)
    return block


def select_top_k(block: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tie-safe top-k of each row of a distance block (D15).

    For each row: t is the k-th smallest distance; every id with distance <= t is a
    candidate; candidates are sorted by (distance, id) and the first k kept. The result
    therefore never depends on the order np.partition happens to leave equal values in.

    Rows are processed one at a time, so the extra memory is O(n), not another block.
    The outputs are new arrays filled by assignment, never views of block, so the caller may
    overwrite block afterwards.

    Args:
        block: (chunk, n) distances.
        k: Number of neighbors; at most n.

    Returns:
        ids (chunk, k) int64, distances (chunk, k) with block's dtype, and tie flags
        (chunk,) bool: True when more than k ids have distance <= t.
    """
    n_rows, n_base = block.shape
    if not 1 <= k <= n_base:
        raise ValueError(f"k={k} must be between 1 and n={n_base}")
    ids = np.empty((n_rows, k), dtype=np.int64)
    distances = np.empty((n_rows, k), dtype=block.dtype)
    ties = np.empty(n_rows, dtype=bool)
    for i in range(n_rows):
        row = block[i]
        t = np.partition(row, k - 1)[k - 1]  # partition sorts a copy of the row
        candidates = np.flatnonzero(row <= t)  # ascending ids
        candidate_distances = row[candidates]  # integer indexing: a copy
        order = np.lexsort((candidates, candidate_distances))  # last key is primary
        ids[i] = candidates[order[:k]]
        distances[i] = candidate_distances[order[:k]]
        ties[i] = candidates.size > k
    return ids, distances, ties


def queries_per_chunk(n_base: int, memory_budget_mb: float) -> int:
    """Number of queries per chunk so that one float64 distance block fits the budget.

    The peak of the ground-truth pass is one block plus O(n) per row in select_top_k,
    on top of the float64 base copy (D16), which is not part of this budget.

    Args:
        n_base: Number of base vectors (block width).
        memory_budget_mb: Budget for one block, in MB (10^6 bytes).

    Returns:
        Queries per chunk, at least 1.
    """
    row_bytes = n_base * BYTES_PER_FLOAT64
    chunk = int(memory_budget_mb * BYTES_PER_MB) // row_bytes
    if chunk < 1:
        raise ValueError(
            f"a budget of {memory_budget_mb} MB is below one row ({row_bytes / BYTES_PER_MB} MB)"
        )
    return chunk


def compute_ground_truth(
    base: np.ndarray,
    queries: np.ndarray,
    k: int,
    memory_budget_mb: float = 256.0,
    chunk_size: int | None = None,
) -> GroundTruth:
    """Exact k nearest neighbors of every query by brute force.

    Args:
        base: (n, d) base vectors.
        queries: (n_queries, d) query vectors.
        k: Number of neighbors.
        memory_budget_mb: Budget for one distance block, in MB.
        chunk_size: Queries per chunk; overrides the budget (tests use it).

    Returns:
        The ground truth, including mean distances for the diagnostic.
    """
    n_queries = queries.shape[0]
    base64 = base.astype(np.float64)  # D16: one float64 copy, outside the block budget
    base_sq_norms = np.einsum("ij,ij->i", base64, base64)  # no (n, d) temporary
    chunk = chunk_size if chunk_size is not None else queries_per_chunk(len(base), memory_budget_mb)

    ids = np.empty((n_queries, k), dtype=np.int64)
    sq_distances = np.empty((n_queries, k), dtype=np.float64)
    ties = np.empty(n_queries, dtype=bool)
    mean_distances = np.empty(n_queries, dtype=np.float64)
    for start in range(0, n_queries, chunk):
        stop = min(start + chunk, n_queries)
        block = squared_distance_block(
            queries[start:stop].astype(np.float64), base64, base_sq_norms
        )
        ids[start:stop], sq_distances[start:stop], ties[start:stop] = select_top_k(block, k)
        np.sqrt(block, out=block)  # safe: select_top_k returned copies
        mean_distances[start:stop] = block.mean(axis=1)
        # Free the block now: otherwise the name still holds it while the next block is
        # computed, and the peak is two blocks instead of one (measured: +256 MB).
        del block
    return GroundTruth(ids, sq_distances, int(ties.sum()), mean_distances)


def distance_ratio_summary(gt: GroundTruth) -> dict[str, float]:
    """Median, p10 and p90 over queries of mean distance / neighbor distance.

    A ratio near 1 means the nearest neighbor is barely closer than an average point, so no
    index can prune much. Queries whose neighbor distance is 0 are excluded and counted (D19).

    Args:
        gt: Ground truth with mean_distances.

    Returns:
        Keys "{first,kth}_{median,p10,p90,n_excluded}".
    """
    summary: dict[str, float] = {}
    neighbor_distances = {
        "first": np.sqrt(gt.sq_distances[:, 0]),
        "kth": np.sqrt(gt.sq_distances[:, -1]),
    }
    for label, distance in neighbor_distances.items():
        valid = distance > 0
        ratio = gt.mean_distances[valid] / distance[valid]
        p10, median, p90 = np.percentile(ratio, [10, 50, 90])
        summary[f"{label}_median"] = float(median)
        summary[f"{label}_p10"] = float(p10)
        summary[f"{label}_p90"] = float(p90)
        summary[f"{label}_n_excluded"] = float(np.count_nonzero(~valid))
    return summary


def cache_key(metadata: dict[str, object], k: int) -> str:
    """Canonical JSON of everything the ground truth depends on.

    Args:
        metadata: Dataset metadata (every parameter that changes the data).
        k: Number of neighbors.

    Returns:
        The JSON text; its hash names the cache file and the full text is stored inside it.
    """
    return json.dumps({**metadata, "k": k, "gt_version": GT_VERSION}, sort_keys=True)


def cache_path(cache_dir: Path, dataset: Dataset, k: int) -> Path:
    """Readable cache file name plus a hash of the full key."""
    meta = dataset.metadata
    digest = hashlib.sha256(cache_key(meta, k).encode()).hexdigest()[:16]
    return cache_dir / f"gt_{dataset.name}_n{meta['n']}_q{meta['n_queries']}_k{k}_{digest}.npz"


def load_or_compute(
    dataset: Dataset, k: int, cache_dir: Path, memory_budget_mb: float = 256.0
) -> tuple[GroundTruth, bool]:
    """Return the cached ground truth if its stored key matches exactly, else compute and save.

    Args:
        dataset: The dataset.
        k: Number of neighbors.
        cache_dir: Directory of cache files.
        memory_budget_mb: Budget for one distance block when computing.

    Returns:
        The ground truth and True on a cache hit.
    """
    key = cache_key(dataset.metadata, k)
    path = cache_path(cache_dir, dataset, k)
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["key"]) == key:
                gt = GroundTruth(
                    ids=stored["ids"],
                    sq_distances=stored["sq_distances"],
                    n_ties=int(stored["n_ties"]),
                    mean_distances=stored["mean_distances"],
                )
                return gt, True

    gt = compute_ground_truth(dataset.base, dataset.queries, k, memory_budget_mb)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        key=np.array(key),
        ids=gt.ids,
        sq_distances=gt.sq_distances,
        n_ties=np.array(gt.n_ties),
        mean_distances=gt.mean_distances,
    )
    os.replace(tmp_path, path)  # atomic: a crash never leaves a half-written cache file
    return gt, False
