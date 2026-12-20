"""P2 measurements of the harness and the exact scan; output saved to docs/p2_measurements.txt.

Usage:
    uv run python scripts/p2_measure.py

Sections:
  a. memory_bytes() of the exact scan at n=20,000, d=128, and its header.
  b. Python call overhead of one search call, raw FAISS vs. through AnnMethod.search.
  c. Calibration: FAISS flat vs. a NumPy float32 brute force, single and batch mode.
  d. BLAS ceiling test: FAISS flat in single mode and in batch with 200 and 1000 queries.
  e. One single-mode exact run at n=100k (uniform) and the projected cost at 1M.
  f. Batch FAISS cpu/wall with short (~14 ms) passes vs passes of at least 1 second.
  g. NumPy batch time split: matrix product, norm additions, top-k selection.
  h. Single-mode ids where FAISS and NumPy disagree, with float64 distances.

Everything runs with 1 thread: the thread variables are set before numpy and faiss load.
"""

import gc
import sys
import time
from collections.abc import Callable
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import numpy as np  # noqa: E402

from annbench.datasets import Dataset, DatasetSpec, load_dataset  # noqa: E402
from annbench.groundtruth import compute_ground_truth  # noqa: E402
from annbench.methods.exact import ExactParams, ExactScan  # noqa: E402
from annbench.methods.registry import BuildConfig, method_entries  # noqa: E402
from annbench.runner import RunSettings, run_method  # noqa: E402
from annbench.timing import SearchFn, measure_qps  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p2_measurements.txt"
N_DEV = 20_000
D = 128
K = 10
P_CORE_GHZ = 4.05  # published M3 performance-core clock (Wikipedia, citing Tom's Hardware)
NEON_FLOPS_PER_CYCLE = 32  # 4 x 128-bit FMA units x 4 float32 lanes x 2 flops
CALL_OVERHEAD_CALLS = 20_000
SHORT_PASSES = 20
LONG_PASS_CALLS = 80  # 80 x ~14 ms = ~1.1 s per pass
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def exact_scan(base: np.ndarray) -> ExactScan:
    """An exact scan holding base."""
    method = ExactScan(base.shape[1], ExactParams())
    method.add(base)
    return method


def numpy_search_fn(base: np.ndarray) -> SearchFn:
    """NumPy float32 brute force with the same expansion as FAISS: |x|^2 - 2 q.x + |q|^2."""
    base_sq = np.einsum("ij,ij->i", base, base)

    def search(xq: np.ndarray, k: int) -> np.ndarray:
        distances = base_sq[np.newaxis, :] - 2.0 * (xq @ base.T)
        distances += np.einsum("ij,ij->i", xq, xq)[:, np.newaxis]
        top = np.argpartition(distances, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(distances, top, axis=1), axis=1)
        return np.take_along_axis(top, order, axis=1).astype(np.int64)

    return search


def section_a() -> None:
    """Serialized size of the exact scan and the part that is not vector data."""
    report("a. memory_bytes() of the exact scan, n=20,000, d=128")
    data = load_dataset(DatasetSpec("uniform", N_DEV, 10, D, 0, 1_000))
    total = exact_scan(data.base).memory_bytes()
    vectors = N_DEV * D * 4
    report(
        f"   total {total:,} bytes; vectors {vectors:,}; header = total - vectors = "
        f"{total - vectors} bytes (expected < 100)"
    )


def section_b() -> None:
    """Cost of one Python-level search call, with and without our wrapper."""
    report("b. Python call overhead: one search call on an index holding one vector")
    one = np.zeros((1, D), dtype=np.float32)
    method = exact_scan(one)
    index = method.faiss_index()
    query = np.zeros((1, D), dtype=np.float32)
    for label, call in (
        ("raw index.search", lambda: index.search(query, 1)),
        ("AnnMethod.search", lambda: method.search(query, 1)),
    ):
        call()
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(CALL_OVERHEAD_CALLS):
                call()
            best = min(best, time.perf_counter() - start)
        report(
            f"   {label:18s} {best / CALL_OVERHEAD_CALLS * 1e6:6.2f} us per call "
            f"(best of 5 x {CALL_OVERHEAD_CALLS:,} calls)"
        )
    report("   (both include one lambda call; the difference is what AnnMethod.search adds)")


def section_c(data: Dataset) -> None:
    """Same timed loop over FAISS and over NumPy, so the ratio isolates the implementation."""
    report("c. Calibration, n=20,000, 1 thread, 1000 queries: FAISS flat vs NumPy float32")
    faiss_search = exact_scan(data.base).search
    np_search = numpy_search_fn(np.ascontiguousarray(data.base))
    for mode in ("single", "batch"):
        f = measure_qps(faiss_search, data.queries, K, repeats=5, mode=mode)
        n = measure_qps(np_search, data.queries, K, repeats=5, mode=mode)
        agree = float(np.mean(f.ids == n.ids))
        report(
            f"   {mode:6s} FAISS {f.qps_median:9,.0f} QPS (cpu/wall {f.cpu_wall_ratio:.2f})  "
            f"NumPy {n.qps_median:9,.0f} QPS (cpu/wall {n.cpu_wall_ratio:.2f})  "
            f"FAISS/NumPy {f.qps_median / n.qps_median:5.2f}  ids equal {agree:.4f}"
        )


def section_d(data: Dataset) -> None:
    """Achieved GFLOP/s against one performance core's NEON ceiling."""
    ceiling = NEON_FLOPS_PER_CYCLE * P_CORE_GHZ
    report(
        f"d. BLAS ceiling test, FAISS flat, 1 thread, n=20,000; one P-core NEON ceiling "
        f"{NEON_FLOPS_PER_CYCLE} flops/cycle x {P_CORE_GHZ} GHz = {ceiling:.1f} GFLOP/s"
    )
    faiss_search = exact_scan(data.base).search
    for label, mode, n_queries in (
        ("single, 1000 q", "single", 1000),
        ("batch,   200 q", "batch", 200),
        ("batch,  1000 q", "batch", 1000),
    ):
        m = measure_qps(faiss_search, data.queries[:n_queries], K, repeats=5, mode=mode)
        gflops = m.qps_median * 2 * N_DEV * D / 1e9
        report(
            f"   {label}: {m.qps_median:9,.0f} QPS  cpu/wall {m.cpu_wall_ratio:.2f}  "
            f"{gflops:6.1f} GFLOP/s = {gflops / ceiling:.2f} x ceiling"
        )
    report(
        "   batch with nq*d >= 128,000 takes FAISS's BLAS path (data reuse plus AMX); a rate "
        "above the NEON ceiling at cpu/wall ~1 shows AMX is involved, not how much of the "
        "speed-up it explains"
    )


def section_e() -> None:
    """Measured exact cost at 100k and its linear projection to 1M (checks D24)."""
    report("e. Single-mode exact scan at n=100,000 (uniform, 1000 queries, 1 thread)")
    data = load_dataset(DatasetSpec("uniform", 100_000, 1_000, D, 0, 100_000))
    gt = compute_ground_truth(data.base, data.queries, K)
    settings = RunSettings(k=K, threads=1, build_threads=1, query_mode="single", repeats=5)
    row = run_method(method_entries(BuildConfig(nlist=512, seed=0))["exact"], data, gt, settings)[0]
    ms_per_query = 1_000 / row.qps
    report(
        f"   QPS {row.qps:,.0f} [{row.qps_min:,.0f}, {row.qps_max:,.0f}]  recall "
        f"{row.recall:.4f}  cpu/wall {row.search_cpu_wall:.2f}  -> {ms_per_query:.3f} ms/query"
    )
    projected = ms_per_query * 10
    report(
        f"   projected at 1M (cost linear in n): {projected:.2f} ms/query; one pass of 1000 "
        f"queries ~{projected:.1f} s. D24 threshold is 20 ms/query: "
        f"{'revisit' if projected > 20 else 'no need to revisit'}"
    )


def cpu_wall_of_passes(fn: Callable[[], None], n_passes: int) -> list[tuple[float, float]]:
    """Time fn n_passes times, garbage collection off; return (wall seconds, cpu/wall) each."""
    fn()  # warm-up
    results = []
    gc.disable()
    try:
        for _ in range(n_passes):
            cpu_start = time.process_time()
            wall_start = time.perf_counter()
            fn()
            wall = time.perf_counter() - wall_start
            cpu = time.process_time() - cpu_start
            results.append((wall, cpu / wall))
    finally:
        gc.enable()
    return results


def section_f(data: Dataset) -> None:
    """Is the 0.77 cpu/wall of a short batch pass a clock artefact? Compare with long passes."""
    report("f. Batch FAISS cpu/wall, 1 thread, n=20,000: short passes vs passes of >= 1 s")
    index = exact_scan(data.base).faiss_index()
    queries = data.queries  # 1000 queries
    tiled = np.ascontiguousarray(np.tile(queries, (LONG_PASS_CALLS, 1)))

    short = cpu_wall_of_passes(lambda: index.search(queries, K), SHORT_PASSES)
    ratios = sorted(ratio for _, ratio in short)
    report(
        f"   short: {SHORT_PASSES} passes of one 1000-query call, each "
        f"~{np.median([w for w, _ in short]) * 1e3:.1f} ms; cpu/wall min {ratios[0]:.2f}, "
        f"median {np.median(ratios):.2f}, max {ratios[-1]:.2f}"
    )

    def many_calls() -> None:
        for _ in range(LONG_PASS_CALLS):
            index.search(queries, K)

    for label, fn in (
        (f"{LONG_PASS_CALLS} calls of 1000 queries", many_calls),
        (f"one call of {len(tiled):,} queries", lambda: index.search(tiled, K)),
    ):
        long = cpu_wall_of_passes(fn, 5)
        walls = [w for w, _ in long]
        ratios = [r for _, r in long]
        qps = LONG_PASS_CALLS * len(queries) / np.median(walls)
        report(
            f"   long:  5 passes of {label}, each ~{np.median(walls):.2f} s; cpu/wall "
            f"{', '.join(f'{r:.2f}' for r in ratios)}; QPS {qps:,.0f}"
        )


def section_g(data: Dataset) -> None:
    """Where the NumPy batch time goes: product, norm additions, top-k selection."""
    report("g. NumPy batch time split, 1000 queries, n=20,000, 1 thread (median of 5 runs)")
    base = np.ascontiguousarray(data.base)
    queries = data.queries
    base_sq = np.einsum("ij,ij->i", base, base)
    query_sq = np.einsum("ij,ij->i", queries, queries)
    holder: dict[str, np.ndarray] = {}

    def product() -> None:
        holder["prod"] = queries @ base.T

    def norm_additions() -> None:
        distances = base_sq[np.newaxis, :] - 2.0 * holder["prod"]
        distances += query_sq[:, np.newaxis]
        holder["dist"] = distances

    def top_k() -> None:
        holder["top"] = np.argpartition(holder["dist"], K - 1, axis=1)[:, :K]

    def sort_top_k() -> None:
        top = holder["top"]
        order = np.argsort(np.take_along_axis(holder["dist"], top, axis=1), axis=1)
        holder["ids"] = np.take_along_axis(top, order, axis=1)

    steps = (
        ("matrix product Q @ B^T", product),
        ("norm additions (2 temporaries)", norm_additions),
        ("argpartition (top-k per row)", top_k),
        ("sort the k winners", sort_top_k),
    )
    medians = {}
    for label, fn in steps:
        medians[label] = float(np.median([w for w, _ in cpu_wall_of_passes(fn, 5)]))
    total = sum(medians.values())
    block_mb = len(queries) * len(base) * 4 / 1e6
    for label, seconds in medians.items():
        report(f"   {label:32s} {seconds * 1e3:7.2f} ms  ({seconds / total:5.1%})")
    flops = 2 * len(queries) * len(base) * base.shape[1]
    report(
        f"   total {total * 1e3:.2f} ms = {len(queries) / total:,.0f} QPS; the product alone runs "
        f"at {flops / medians[steps[0][0]] / 1e9:.1f} GFLOP/s; each (1000 x 20,000) float32 "
        f"array is {block_mb:.0f} MB"
    )


def section_h(data: Dataset) -> None:
    """The ids where NumPy and FAISS disagree in single mode, with exact distances."""
    report("h. Single-mode ids where FAISS and NumPy disagree (n=20,000, 1000 queries, k=10)")
    faiss_search = exact_scan(data.base).search
    np_search = numpy_search_fn(np.ascontiguousarray(data.base))
    faiss_ids = np.vstack([faiss_search(data.queries[i : i + 1], K) for i in range(1000)])
    numpy_ids = np.vstack([np_search(data.queries[i : i + 1], K) for i in range(1000)])
    base64 = data.base.astype(np.float64)
    queries64 = data.queries.astype(np.float64)

    def sq_dist(q: int, i: int) -> float:
        diff = queries64[q] - base64[i]
        return float(diff @ diff)

    rows, ranks = np.nonzero(faiss_ids != numpy_ids)
    report(f"   {len(rows)} of {faiss_ids.size:,} entries differ")
    for q, rank in zip(rows, ranks, strict=True):
        f_id, n_id = int(faiss_ids[q, rank]), int(numpy_ids[q, rank])
        f_d, n_d = sq_dist(q, f_id), sq_dist(q, n_id)
        report(
            f"   query {q:4d} rank {rank}: FAISS id {f_id:5d} d^2={f_d:.7f}  NumPy id {n_id:5d} "
            f"d^2={n_d:.7f}  gap {abs(f_d - n_d):.1e} ({abs(f_d - n_d) / f_d:.1e} relative)"
        )


def main() -> None:
    """Run all sections and save the output."""
    report(f"P2 measurements ({time.strftime('%Y-%m-%d %H:%M')}), Apple M3, 1 thread")
    report()
    section_a()
    report()
    section_b()
    report()
    dev = load_dataset(DatasetSpec("uniform", N_DEV, 1_000, D, 0, N_DEV))
    section_c(dev)
    report()
    section_d(dev)
    report()
    section_e()
    report()
    section_f(dev)
    report()
    section_g(dev)
    report()
    section_h(dev)
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
