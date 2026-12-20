"""Full time breakdown of IVF+PQ+rerank at clustered n=100,000, nprobe=32, one thread.

Output saved to docs/p4_rerank_breakdown.txt (for report question 4).

Usage:
    uv run python scripts/p4_rerank_breakdown.py

Extends scripts/p4_rerank_split.py with two controls:
  1. IVF+PQ alone asked for k=100, the number of candidates the re-rank wrapper asks its base
     index for (factor 10 x k=10). This splits "re-ranking" into
       (i)  keeping 100 results instead of 10 (a bigger heap during the scan, more output), and
       (ii) the 100 exact distances plus the final sort down to 10.
  2. The one-vector-per-list trick applied to IVF-Flat. IVF-Flat builds no table per list, so
     its per-list cost is pure overhead; IVF+PQ's per-list cost minus it is the table work.

Every timing is a median of 5 passes over 1,000 single-thread queries after a warm-up pass
(measure_qps). Because each figure is a difference of medians, the whole set of timings is
measured ROUNDS times. The breakdown is derived from the median of each raw timing, so its
parts add up to the total; the range shows the same row derived from each round alone.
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

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p4_rerank_breakdown.txt"
N = 100_000
D = 128
K = 10
RERANK_FACTOR = 10
K_CANDIDATES = RERANK_FACTOR * K
NPROBE = 32
ROUNDS = 5
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def us_per_query(search: SearchFn, queries: np.ndarray, k: int) -> float:
    """Median microseconds per query, benchmark protocol."""
    return 1e6 / measure_qps(search, queries, k, repeats=5).qps_median


def ids_of(index: faiss.Index) -> SearchFn:
    """A search function returning the ids of a raw FAISS index."""
    return lambda xq, k: index.search(xq, k)[1]


def one_vector_per_list(index: faiss.IndexIVF, nlist: int) -> faiss.IndexIVF:
    """A copy of a trained IVF index holding only its centroids: one vector in each list."""
    clone = faiss.clone_index(index)
    clone.reset()
    clone.add(index.quantizer.reconstruct_n(0, nlist))
    sizes = [clone.invlists.list_size(i) for i in range(nlist)]
    if min(sizes) != 1 or max(sizes) != 1:
        raise RuntimeError(f"expected one vector per list, got sizes {min(sizes)}..{max(sizes)}")
    return clone


def raw_timings(
    flat: IvfFlat, pq: IvfPq, rerank: IvfPqRerank, tiny_pq: faiss.IndexIVF,
    tiny_flat: faiss.IndexIVF, queries: np.ndarray,
) -> dict[str, float]:  # fmt: skip
    """Time every search once, in us per query (each a median of 5 passes)."""
    quantizer = tiny_pq.quantizer  # same centroids as IVF-Flat's (docs/p4_measurements.txt)
    timings = {
        "coarse_1": us_per_query(lambda xq, k: quantizer.search(xq, k)[1], queries, 1),
        "coarse_n": us_per_query(lambda xq, k: quantizer.search(xq, k)[1], queries, NPROBE),
    }
    for name, tiny in (("tiny_pq", tiny_pq), ("tiny_flat", tiny_flat)):
        tiny.nprobe = 1
        timings[f"{name}_1"] = us_per_query(ids_of(tiny), queries, K)
        tiny.nprobe = NPROBE
        timings[f"{name}_n"] = us_per_query(ids_of(tiny), queries, K)
    timings["pq_k10"] = us_per_query(pq.search, queries, K)
    timings["pq_k100"] = us_per_query(pq.search, queries, K_CANDIDATES)
    timings["rerank"] = us_per_query(rerank.search, queries, K)
    timings["flat"] = us_per_query(flat.search, queries, K)
    return timings


def breakdown(t: dict[str, float], codes_scanned: float) -> dict[str, float]:
    """Derive the breakdown from one set of raw timings; the parts add up to t["rerank"].

    The cost of one more list is the extra time from nprobe=1 to nprobe=NPROBE in the
    one-vector index, minus the extra coarse-search time, divided by the NPROBE - 1 extra lists.
    """
    extra_coarse = t["coarse_n"] - t["coarse_1"]
    pq_list = (t["tiny_pq_n"] - t["tiny_pq_1"] - extra_coarse) / (NPROBE - 1)
    flat_list = (t["tiny_flat_n"] - t["tiny_flat_1"] - extra_coarse) / (NPROBE - 1)
    per_query_table = t["tiny_pq_1"] - t["coarse_1"] - pq_list
    scanning = t["pq_k10"] - t["coarse_n"] - per_query_table - NPROBE * pq_list
    return {
        **t,
        "coarse": t["coarse_n"],
        "per_query_table": per_query_table,
        "pq_per_list": pq_list,
        "flat_per_list": flat_list,
        "table_per_list": pq_list - flat_list,
        "lists_table": NPROBE * (pq_list - flat_list),
        "lists_overhead": NPROBE * flat_list,
        "scanning": scanning,
        "ns_per_code": 1e3 * scanning / codes_scanned,
        "keep_100": t["pq_k100"] - t["pq_k10"],
        "exact_100": t["rerank"] - t["pq_k100"],
        "us_per_candidate": (t["rerank"] - t["pq_k100"]) / K_CANDIDATES,
    }


def main() -> None:
    """Build the indexes, measure ROUNDS times, and print the breakdown."""
    nlist = default_nlist(N)
    spec = DatasetSpec("clustered", N, 1_000, D, 0, default_train_size(N, nlist),
                       100, 16, 0.1, 1.0)  # fmt: skip
    data = load_dataset(spec)
    seeds = method_seeds(0)
    pq_params = {"nlist": nlist, "seed": seeds.kmeans, "pq_seed": seeds.pq}
    flat = IvfFlat(D, IvfFlatParams(nlist=nlist, seed=seeds.kmeans))
    pq = IvfPq(D, IvfPqParams(**pq_params))
    rerank = IvfPqRerank(D, IvfPqRerankParams(**pq_params, rerank_factor=RERANK_FACTOR))
    for method in (flat, pq, rerank):
        method.train(data.train)
        method.add(data.base)
        method.set_knob("nprobe", NPROBE)

    tiny_pq = one_vector_per_list(pq.faiss_index(), nlist)
    tiny_flat = one_vector_per_list(flat.faiss_index(), nlist)
    quantizer = pq.faiss_index().quantizer
    full_sizes = np.array([pq.faiss_index().invlists.list_size(i) for i in range(nlist)])
    _, probed = quantizer.search(data.queries, NPROBE)
    codes_scanned = float(full_sizes[probed].sum(axis=1).mean())

    rounds = [
        raw_timings(flat, pq, rerank, tiny_pq, tiny_flat, data.queries) for _ in range(ROUNDS)
    ]
    # Median of each raw timing first, then derive: the parts then add up to the total.
    mid = breakdown({key: float(np.median([r[key] for r in rounds])) for key in rounds[0]},
                    codes_scanned)  # fmt: skip
    per_round = [breakdown(r, codes_scanned) for r in rounds]
    low = {key: min(r[key] for r in per_round) for key in mid}
    high = {key: max(r[key] for r in per_round) for key in mid}

    def line(label: str, key: str, share: bool = True) -> None:
        spread = f"[{low[key]:7.2f} .. {high[key]:7.2f}]"
        percent = f"{mid[key] / mid['rerank']:6.1%}" if share else " " * 6
        report(f"   {label:50s} {mid[key]:8.2f}  {percent}  {spread}")

    report(f"clustered n={N:,}, nlist={nlist}, nprobe={NPROBE}, m=16, nbits=8, 1,000 queries, "
           f"1 thread (faiss omp max threads {faiss.omp_get_max_threads()}), AC power")  # fmt: skip
    report(f"full index: {codes_scanned:,.0f} codes scanned per query on average; "
           f"re-rank factor {RERANK_FACTOR}, so the base index is asked for k={K_CANDIDATES}")
    report(f"each raw timing: median of {ROUNDS} rounds, each round the median of 5 passes; "
           "derived rows use those medians; [min .. max] = the row in each round alone")
    report()
    report("raw timings, us per query")
    line("IVF+PQ, k=10", "pq_k10", share=False)
    line(f"IVF+PQ, k={K_CANDIDATES}", "pq_k100", share=False)
    line(f"IVF+PQ+rerank, k=10, factor {RERANK_FACTOR}", "rerank", share=False)
    line("IVF-Flat, k=10 (reference)", "flat", share=False)
    report()
    report("control 2: one vector per list, cost of one more probed list, us")
    line("IVF+PQ   (table assembly + overhead + 1 code)", "pq_per_list", share=False)
    line("IVF-Flat (overhead + 1 full vector)", "flat_per_list", share=False)
    line("difference = table assembly per list", "table_per_list", share=False)
    report()
    report("breakdown of IVF+PQ+rerank, us per query, share of the total")
    line("(a) coarse search, 32 nearest centroids", "coarse")
    line("    per-query table (query x PQ centroids)", "per_query_table")
    line(f"(b) per-list table assembly, {NPROBE} lists", "lists_table")
    line(f"    per-list overhead, {NPROBE} lists", "lists_overhead")
    line(f"(c) scanning {codes_scanned:,.0f} codes ({mid['ns_per_code']:.2f} ns each)", "scanning")
    line(f"(d.i) keeping {K_CANDIDATES} results instead of {K}", "keep_100")
    line(f"(d.ii) {K_CANDIDATES} exact distances + final sort", "exact_100")
    line("total (IVF+PQ+rerank)", "rerank")
    report()
    report(f"cost per exact candidate: {mid['us_per_candidate'] * 1e3:.0f} ns "
           f"[{low['us_per_candidate'] * 1e3:.0f} .. {high['us_per_candidate'] * 1e3:.0f}]")
    report("caveat: every row except the raw timings is a difference of medians; the per-list "
           "rows also hold one code or one vector scanned per list")  # fmt: skip
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
