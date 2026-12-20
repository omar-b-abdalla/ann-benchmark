"""The --prepare-only command: build a dataset, get its ground truth, print what it cost."""

import time
import tracemalloc
from pathlib import Path

from annbench.datasets import DatasetSpec, load_dataset
from annbench.groundtruth import (
    BYTES_PER_FLOAT64,
    BYTES_PER_MB,
    distance_ratio_summary,
    load_or_compute,
    queries_per_chunk,
)


def prepare(
    spec: DatasetSpec, data_dir: Path, k: int, cache_dir: Path, memory_budget_mb: float
) -> None:
    """Build the dataset, compute or load its ground truth, and print a report.

    On a cache miss the pass runs under tracemalloc, which sees numpy's allocations, so the
    printed peak is measured, not estimated. Memory that BLAS allocates internally is not
    traced.

    Args:
        spec: Dataset to build.
        data_dir: Directory with the SIFT files.
        k: Number of neighbors.
        cache_dir: Ground-truth cache directory.
        memory_budget_mb: Budget for one distance block, in MB.
    """
    start = time.perf_counter()
    dataset = load_dataset(spec, data_dir)
    data_seconds = time.perf_counter() - start
    n, d = dataset.base.shape
    print(
        f"dataset   {dataset.name}: n={n:,} n_queries={len(dataset.queries):,} d={d} "
        f"train_size={len(dataset.train):,} seed={spec.seed}"
    )
    print(f"data      built in {data_seconds:.2f} s")

    chunk = queries_per_chunk(n, memory_budget_mb)
    block_mb = min(chunk, len(dataset.queries)) * n * BYTES_PER_FLOAT64 / BYTES_PER_MB
    base64_mb = n * d * BYTES_PER_FLOAT64 / BYTES_PER_MB

    tracemalloc.start()
    traced_before, _ = tracemalloc.get_traced_memory()
    start = time.perf_counter()
    gt, hit = load_or_compute(dataset, k, cache_dir, memory_budget_mb)
    gt_seconds = time.perf_counter() - start
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"truth     cache {'hit' if hit else 'miss'}, {gt_seconds:.2f} s, k={k}")
    print(
        f"memory    budget {memory_budget_mb:.0f} MB -> {chunk} queries/chunk, "
        f"block {block_mb:.1f} MB, float64 base copy {base64_mb:.1f} MB"
    )
    if hit:
        print("memory    measured peak: n/a (cache hit, nothing computed)")
    else:
        peak_mb = (traced_peak - traced_before) / BYTES_PER_MB
        print(
            f"memory    measured peak {peak_mb:.1f} MB "
            f"(= base copy + block + {peak_mb - base64_mb - block_mb:.1f} MB other)"
        )
    print(
        f"ties      {gt.n_ties} of {len(gt.ids)} queries have more than k ids at the k-th distance"
    )

    summary = distance_ratio_summary(gt)
    for label, name in (("first", "1st"), ("kth", f"{k}th")):
        print(
            f"ratio     mean dist / {name:>4s} neighbour dist: "
            f"median {summary[f'{label}_median']:.3f}  p10 {summary[f'{label}_p10']:.3f}  "
            f"p90 {summary[f'{label}_p90']:.3f}  "
            f"(excluded, distance 0: {int(summary[f'{label}_n_excluded'])})"
        )
