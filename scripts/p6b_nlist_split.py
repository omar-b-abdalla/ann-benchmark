"""Split IVF-Flat's full-scan time on SIFT 100k into coarse search and list scanning (P6b).

Output saved to docs/p6b_nlist_split.txt.

Usage:
    uv run python scripts/p6b_nlist_split.py

The nlist experiment found that a full scan (nprobe = nlist) gets slower by about 0.56 us per
extra cell, while the P4 control measured 0.05 us per extra probed list. Same split as P3:
  (a) coarse search = the quantizer alone, asked for the nprobe = nlist nearest centroids;
  (b) list scanning = full search minus (a).
Same control as P4: a copy of the index with one vector per list. Its extra time from
nprobe = 1 to nprobe = P, minus the extra coarse time, divided by P - 1, is the cost of one
more probed list. It is measured at P = 32 (as in P4) and at P = nlist (as in a full scan).

Data, training sample and seeds are the nlist experiment's (train_size = n, D58). Each raw
timing is the median of ROUNDS rounds, each round the benchmark protocol (warm-up, then the
median of 5 repeats of at least 0.2 s).
"""

import sys
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import faiss  # noqa: E402
import numpy as np  # noqa: E402

from annbench.app import build_config_from_args, spec_from_args  # noqa: E402
from annbench.cli import build_parser  # noqa: E402
from annbench.datasets import load_dataset  # noqa: E402
from annbench.methods.registry import method_entries  # noqa: E402
from annbench.timing import SearchFn, measure_qps  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p6b_nlist_split.txt"
NLISTS = (256, 1024, 2048)
K = 10
P4_NPROBE = 32
ROUNDS = 3
WINDOW_SECONDS = 0.2
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def us_per_query(search: SearchFn, queries: np.ndarray, k: int) -> float:
    """Median microseconds per query, benchmark protocol."""
    qps = measure_qps(search, queries, k, repeats=5, min_window_seconds=WINDOW_SECONDS)
    return 1e6 / qps.qps_median


def one_vector_per_list(index: faiss.IndexIVF, nlist: int) -> faiss.IndexIVF:
    """A copy of a trained IVF index holding only its centroids: one vector in each list."""
    clone = faiss.clone_index(index)
    clone.reset()
    clone.add(index.quantizer.reconstruct_n(0, nlist))
    sizes = [clone.invlists.list_size(i) for i in range(nlist)]
    if min(sizes) != 1 or max(sizes) != 1:
        raise RuntimeError(f"expected one vector per list, got sizes {min(sizes)}..{max(sizes)}")
    return clone


def ids_of(index: faiss.IndexIVF, nprobe: int) -> SearchFn:
    """Search function of a raw FAISS IVF index at a fixed nprobe."""
    def search(xq: np.ndarray, k: int) -> np.ndarray:
        index.nprobe = nprobe
        return index.search(xq, k)[1]
    return search


def raw_timings(index: faiss.IndexIVF, tiny: faiss.IndexIVF, nlist: int,
                queries: np.ndarray) -> dict[str, float]:  # fmt: skip
    """One round of every timing, us per query."""
    def coarse(xq: np.ndarray, k: int) -> np.ndarray:
        return index.quantizer.search(xq, k)[1]

    return {
        "coarse_1": us_per_query(coarse, queries, 1),
        "coarse_p4": us_per_query(coarse, queries, P4_NPROBE),
        "coarse_all": us_per_query(coarse, queries, nlist),
        "tiny_1": us_per_query(ids_of(tiny, 1), queries, K),
        "tiny_p4": us_per_query(ids_of(tiny, P4_NPROBE), queries, K),
        "tiny_all": us_per_query(ids_of(tiny, nlist), queries, K),
        "full": us_per_query(ids_of(index, nlist), queries, K),
    }


def main() -> None:
    """Build IVF-Flat at each cell count, time the parts and save the report."""
    args = build_parser().parse_args(["--dataset", "sift1m", "--n", "100000",
                                      "--n-queries", "1000", "--train-size", "100000"])  # fmt: skip
    data = load_dataset(spec_from_args(args), args.data_dir)
    n = data.base.shape[0]
    report(f"SIFT n={n:,}, {len(data.queries):,} queries, k={K}, train sample "
           f"{data.train.shape[0]:,}, faiss {faiss.__version__}, threads "
           f"{faiss.omp_get_max_threads()}; each timing the median of {ROUNDS} rounds")
    report("full = search at nprobe = nlist; (a) coarse = quantizer.search for nlist centroids;")
    report("(b) lists = full - (a); per list = (b) / nlist; per vector = (b) / n")
    report("control = one-vector-per-list copy: cost of one more probed list, "
           f"from nprobe 1 to {P4_NPROBE} (as P4) and from 1 to nlist")
    report()
    report("  nlist   vectors/list    full us   (a) coarse us   share   (b) lists us   per list us"
           "   per vector ns   control 1->32 us   control 1->nlist us")  # fmt: skip
    for nlist in NLISTS:
        entry = method_entries(build_config_from_args(args, nlist))["ivf_flat"]
        method = entry.cls(data.base.shape[1], entry.params)
        method.train(data.train)
        method.add(data.base)
        index = method.faiss_index()
        tiny = one_vector_per_list(index, nlist)
        rounds = [raw_timings(index, tiny, nlist, data.queries) for _ in range(ROUNDS)]
        t = {key: float(np.median([r[key] for r in rounds])) for key in rounds[0]}
        lists = t["full"] - t["coarse_all"]
        control_p4 = (t["tiny_p4"] - t["tiny_1"] - (t["coarse_p4"] - t["coarse_1"])) \
            / (P4_NPROBE - 1)  # fmt: skip
        control_all = (t["tiny_all"] - t["tiny_1"] - (t["coarse_all"] - t["coarse_1"])) \
            / (nlist - 1)  # fmt: skip
        report(f"  {nlist:5d}   {n / nlist:12.1f}   {t['full']:8.1f}   {t['coarse_all']:13.1f}"
               f"   {t['coarse_all'] / t['full']:5.1%}   {lists:12.1f}   {lists / nlist:11.3f}"
               f"   {1e3 * lists / n:13.2f}   {control_p4:16.3f}"
               f"   {control_all:19.3f}")  # fmt: skip
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
