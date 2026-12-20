"""P3 measurements of LSH and IVF; output saved to docs/p3_measurements.txt (at n=100,000).

Usage:
    uv run python scripts/p3_measure.py            # n=100,000, 1,000 queries, saves the file
    uv run python scripts/p3_measure.py 20000      # quick check, prints only

Sections:
  a. Memory: measured serialized size vs. the arithmetic, LSH per nbits and IVF, uniform data.
  b. IVF on clustered data: time to find the nearest centroids (quantizer search alone) vs.
     the full IVF search, and the fraction of the database scanned (ndis / n) vs. nprobe/nlist,
     for nprobe = 1, 16, 128 and nlist.
  c. QPS max/min ratio per method, read from the CSVs of the benchmark runs at this n.

Everything runs with 1 thread. Section b reads FAISS's search counter, so this script
imports faiss directly.
"""

import csv
import sys
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import faiss  # noqa: E402
import numpy as np  # noqa: E402

from annbench.datasets import Dataset, DatasetSpec, load_dataset  # noqa: E402
from annbench.groundtruth import compute_ground_truth  # noqa: E402
from annbench.methods.ivf import IvfFlat, IvfFlatParams  # noqa: E402
from annbench.methods.lsh import LSH_NBITS, Lsh, LshParams  # noqa: E402
from annbench.methods.registry import method_seeds  # noqa: E402
from annbench.metrics import recall_at_k  # noqa: E402
from annbench.sizing import default_nlist, default_train_size  # noqa: E402
from annbench.timing import measure_qps  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p3_measurements.txt"
D = 128
K = 10
SEED = 0
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def dataset(name: str, n: int, n_queries: int) -> Dataset:
    """The benchmark's dataset at this n, with the default training size."""
    clustered = {"n_clusters": 100, "intrinsic_dim": 16, "noise": 0.1, "center_spread": 1.0}
    spec = DatasetSpec(
        name=name, n=n, n_queries=n_queries, d=D, seed=SEED,
        train_size=default_train_size(n, default_nlist(n)),
        **(clustered if name == "clustered" else {}),
    )  # fmt: skip
    return load_dataset(spec)


def section_a(n: int) -> None:
    """Serialized size against the arithmetic for every LSH length and for IVF."""
    report(f"a. Memory, uniform n={n:,}, d={D}: measured serialized bytes vs arithmetic")
    data = dataset("uniform", n, 10)
    seeds = method_seeds(SEED)
    lsh_seed, kmeans_seed = seeds.lsh, seeds.kmeans
    report("   LSH arithmetic = n*nbits/8 (codes) + nbits*d*4 (projection) + d*4 (mean)")
    report("   nbits      codes   projection   arithmetic     measured   gap bytes   gap %")
    for nbits in LSH_NBITS:
        method = Lsh(D, LshParams(nbits=nbits, seed=lsh_seed))
        method.train(data.train)
        method.add(data.base)
        codes, matrix = n * nbits // 8, nbits * D * 4
        expected = codes + matrix + D * 4
        measured = method.memory_bytes()
        gap = measured - expected
        report(f"   {nbits:5d} {codes:10,d} {matrix:12,d} {expected:12,d} {measured:12,d}"
               f" {gap:11,d} {gap / measured:7.3%}")  # fmt: skip
    nlist = default_nlist(n)
    method = IvfFlat(D, IvfFlatParams(nlist=nlist, seed=kmeans_seed))
    method.train(data.train)
    method.add(data.base)
    vectors, centroids = n * (4 * D + 8), nlist * D * 4
    expected = vectors + centroids
    measured = method.memory_bytes()
    gap = measured - expected
    report(
        f"   IVFFlat nlist={nlist}: n*(4d+8) = {vectors:,} + nlist*d*4 = {centroids:,} "
        f"-> {expected:,}; measured {measured:,}; gap {gap:,} bytes ({gap / measured:.3%})"
    )
    report(f"   (the gap includes one list size per cell: nlist*8 = {nlist * 8:,} bytes)")
    report()


def section_b(n: int, n_queries: int) -> None:
    """Quantizer time vs full IVF time, and fraction scanned vs nprobe/nlist."""
    nlist = default_nlist(n)
    report(f"b. IVF on clustered n={n:,}, {n_queries:,} queries, nlist={nlist}, single-query mode")
    data = dataset("clustered", n, n_queries)
    gt = compute_ground_truth(data.base, data.queries, K)
    kmeans_seed = method_seeds(SEED).kmeans
    method = IvfFlat(D, IvfFlatParams(nlist=nlist, seed=kmeans_seed))
    method.train(data.train)
    method.add(data.base)
    index = method.faiss_index()
    sizes = np.array([index.invlists.list_size(i) for i in range(nlist)])
    report(f"   list sizes: min {sizes.min()}, median {int(np.median(sizes))}, max {sizes.max()},"
           f" mean {sizes.mean():.1f}; sum(size^2)/sum(size)/mean = "
           f"{(sizes**2).sum() / sizes.sum() / sizes.mean():.3f}")  # fmt: skip

    def quantizer_search(xq: np.ndarray, k: int) -> np.ndarray:
        _, cells = index.quantizer.search(xq, k)
        return cells

    report("   nprobe  recall  quantizer us/query  full us/query  quantizer share"
           "  fraction scanned  nprobe/nlist  ratio")  # fmt: skip
    for nprobe in (1, 16, 128, nlist):
        method.set_knob("nprobe", nprobe)
        quantizer = measure_qps(quantizer_search, data.queries, nprobe, repeats=5)
        full = measure_qps(method.search, data.queries, K, repeats=5)
        stats = faiss.cvar.indexIVF_stats
        stats.reset()
        method.search(data.queries, K)  # one untimed pass to count distances
        scanned = stats.ndis / (n_queries * n)
        quantizer_us, full_us = 1e6 / quantizer.qps_median, 1e6 / full.qps_median
        report(f"   {nprobe:6d}  {recall_at_k(full.ids, gt.ids):.4f}  {quantizer_us:18.1f}"
               f"  {full_us:13.1f}  {quantizer_us / full_us:15.1%}  {scanned:16.4f}"
               f"  {nprobe / nlist:12.4f}  {scanned / (nprobe / nlist):5.2f}")  # fmt: skip
    report()


def section_c(n: int) -> None:
    """QPS max/min per method from the benchmark CSVs at this n."""
    report(f"c. QPS max/min ratio per method, from the benchmark CSVs at n={n:,}")
    for name in ("uniform", "clustered"):
        path = Path("results") / f"{name}_n{n}" / f"{name}_n{n}_d{D}_k{K}.csv"
        if not path.exists():
            report(f"   {name}: no CSV at {path}")
            continue
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        for method in dict.fromkeys(row["method"] for row in rows):
            ratios = [float(r["qps_max"]) / float(r["qps_min"]) for r in rows
                      if r["method"] == method]  # fmt: skip
            report(f"   {name:9s} {method:9s} max/min: median {np.median(ratios):.3f},"
                   f" worst {max(ratios):.3f} over {len(ratios)} rows")  # fmt: skip
    report()


def main() -> None:
    """Run every section; save the output only for the n=100,000 run."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    n_queries = 1_000 if n >= 100_000 else 200
    report(f"faiss {faiss.__version__}, numpy {np.__version__}, threads 1, seed {SEED}")
    report()
    section_a(n)
    section_b(n, n_queries)
    section_c(n)
    if n == 100_000:
        OUTPUT.write_text("\n".join(LINES) + "\n")
        print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
