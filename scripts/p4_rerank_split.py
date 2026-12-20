"""Where the time of IVF+PQ+rerank goes at clustered n=100,000, nprobe=32, one thread.

Output saved to docs/p4_rerank_split.txt.

Usage:
    uv run python scripts/p4_rerank_split.py

FAISS does not time its internal steps, so the split comes from differences between searches
that share every step but one (all single-query, median of 5 passes over 1,000 queries):
  coarse     quantizer.search alone, nprobe centroids.
  per list   an IVF+PQ index with the same trained quantizer and PQ but only one vector per
             list (the centroids themselves), searched at nprobe=1 and nprobe=32; the extra
             time per extra list is the per-list cost (table assembly plus loop overhead),
             with only one code to scan.
  per query  what the one-vector index costs at nprobe=1 beyond coarse search and one list:
             the per-query table init.
  scanning   full IVF+PQ search minus all of the above.
  re-ranking IVF+PQ+rerank (factor 10) minus IVF+PQ at the same nprobe.
"""

import sys
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import faiss  # noqa: E402
import numpy as np  # noqa: E402

from annbench.datasets import DatasetSpec, load_dataset  # noqa: E402
from annbench.methods.ivf import IvfFlat, IvfFlatParams  # noqa: E402
from annbench.methods.ivf_pq import IvfPq, IvfPqParams  # noqa: E402
from annbench.methods.ivf_pq_rerank import IvfPqRerank, IvfPqRerankParams  # noqa: E402
from annbench.methods.registry import method_seeds  # noqa: E402
from annbench.sizing import default_nlist, default_train_size  # noqa: E402
from annbench.timing import SearchFn, measure_qps  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p4_rerank_split.txt"
N = 100_000
D = 128
K = 10
NPROBE = 32
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def us_per_query(search: SearchFn, queries: np.ndarray, k: int = K) -> float:
    """Median microseconds per query, benchmark protocol."""
    return 1e6 / measure_qps(search, queries, k, repeats=5).qps_median


def ids_of(index: faiss.Index) -> SearchFn:
    """A search function returning the ids of a raw FAISS index."""
    return lambda xq, k: index.search(xq, k)[1]


def main() -> None:
    """Build the indexes, time each variant, and print the split."""
    nlist = default_nlist(N)
    spec = DatasetSpec("clustered", N, 1_000, D, 0, default_train_size(N, nlist),
                       100, 16, 0.1, 1.0)  # fmt: skip
    data = load_dataset(spec)
    seeds = method_seeds(0)
    pq_params = {"nlist": nlist, "seed": seeds.kmeans, "pq_seed": seeds.pq}
    flat = IvfFlat(D, IvfFlatParams(nlist=nlist, seed=seeds.kmeans))
    pq = IvfPq(D, IvfPqParams(**pq_params))
    rerank = IvfPqRerank(D, IvfPqRerankParams(**pq_params, rerank_factor=10))
    for method in (flat, pq, rerank):
        method.train(data.train)
        method.add(data.base)
        method.set_knob("nprobe", NPROBE)

    # Same trained quantizer and PQ, one vector per list: each centroid lands in its own list.
    pq_index = pq.faiss_index()
    one_per_list = faiss.clone_index(pq_index)
    one_per_list.reset()
    one_per_list.add(pq_index.quantizer.reconstruct_n(0, nlist))
    sizes = [one_per_list.invlists.list_size(i) for i in range(nlist)]
    full_sizes = np.array([pq_index.invlists.list_size(i) for i in range(nlist)])

    q = data.queries
    quantizer = pq_index.quantizer
    coarse_1 = us_per_query(lambda xq, k: quantizer.search(xq, k)[1], q, 1)
    coarse_n = us_per_query(lambda xq, k: quantizer.search(xq, k)[1], q, NPROBE)
    one_per_list.nprobe = 1
    tiny_1 = us_per_query(ids_of(one_per_list), q)
    one_per_list.nprobe = NPROBE
    tiny_n = us_per_query(ids_of(one_per_list), q)
    pq_full = us_per_query(pq.search, q)
    rerank_full = us_per_query(rerank.search, q)
    flat_full = us_per_query(flat.search, q)

    per_list = (tiny_n - tiny_1 - (coarse_n - coarse_1)) / (NPROBE - 1)
    per_query = tiny_1 - coarse_1 - per_list
    lists_total = NPROBE * per_list
    scanning = pq_full - coarse_n - per_query - lists_total
    reranking = rerank_full - pq_full
    _, probed = quantizer.search(q, NPROBE)
    codes_scanned = full_sizes[probed].sum(axis=1).mean()

    report(f"clustered n={N:,}, nlist={nlist}, nprobe={NPROBE}, m=16, 1,000 queries, 1 thread")
    report(f"one-vector index: list sizes min {min(sizes)}, max {max(sizes)}; "
           f"full index: {codes_scanned:,.0f} codes scanned per query on average")  # fmt: skip
    report()
    report("raw timings, us per query (median of 5 passes)")
    report(f"   quantizer.search, nprobe=1 / 32      {coarse_1:8.2f} / {coarse_n:8.2f}")
    report(f"   one-vector IVF+PQ, nprobe=1 / 32     {tiny_1:8.2f} / {tiny_n:8.2f}")
    report(f"   IVF+PQ, nprobe=32                    {pq_full:8.2f}")
    report(f"   IVF+PQ+rerank, nprobe=32, factor 10  {rerank_full:8.2f}")
    report(f"   IVF-Flat, nprobe=32 (reference)      {flat_full:8.2f}")
    report()
    report("split of IVF+PQ+rerank, us per query")
    total = rerank_full
    for label, value in (
        ("(a) coarse search (incl. one Python call)", coarse_n),
        ("    per-query table init", per_query),
        (f"(b) per-list work, {NPROBE} lists x {per_list:.2f} us", lists_total),
        (
            f"(c) scanning {codes_scanned:,.0f} codes "
            f"({1e3 * scanning / codes_scanned:.2f} ns each)",
            scanning,
        ),
        ("(d) re-ranking 100 candidates", reranking),
    ):
        report(f"   {label:52s} {value:8.2f}  {value / total:6.1%}")
    report(f"   {'total':52s} {total:8.2f}")
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
