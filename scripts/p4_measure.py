"""P4 part 3 measurements; output saved to docs/p4_measurements.txt when every section runs.

Usage:
    uv run python scripts/p4_measure.py          # every section, saves the output file
    uv run python scripts/p4_measure.py a b      # only some sections, prints only

Sections:
  a. HNSW efConstruction rule (A42): 40 vs 200 on uniform data; recall@10 at efSearch=64
     (n=20,000, 200 queries) and build times at n=20,000 and 100,000, projected to 1M.
  b. PQ sensitivity: m in {8, 16, 32}, clustered n=20,000, recall@10 at nprobe=nlist, memory.
  c. Coarse centroids of IVF-Flat and IVF+PQ at n=100,000 (clustered), same sample and seed.
  d. Memory at n=100,000 (clustered): arithmetic vs measured, read from the benchmark CSV.

Everything runs with 1 thread, through the AnnMethod classes.
"""

import csv
import math
import sys
import time
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import numpy as np  # noqa: E402

from annbench.datasets import Dataset, DatasetSpec, load_dataset  # noqa: E402
from annbench.groundtruth import BYTES_PER_MB, compute_ground_truth  # noqa: E402
from annbench.methods.base import AnnMethod  # noqa: E402
from annbench.methods.hnsw import Hnsw, HnswParams  # noqa: E402
from annbench.methods.ivf import IvfFlat, IvfFlatParams  # noqa: E402
from annbench.methods.ivf_pq import IvfPq, IvfPqParams  # noqa: E402
from annbench.methods.registry import method_seeds  # noqa: E402
from annbench.metrics import recall_at_k  # noqa: E402
from annbench.sizing import default_nlist, default_train_size  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p4_measurements.txt"
D = 128
K = 10
SEED = 0
N_1M = 1_000_000
BUILD_LIMIT_MINUTES = 30
RECALL_GAIN_NEEDED = 0.02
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


def build(method: AnnMethod, data: Dataset) -> float:
    """Train and add; return the wall seconds."""
    start = time.perf_counter()
    method.train(data.train)
    method.add(data.base)
    return time.perf_counter() - start


def section_a() -> str:
    """Apply the efConstruction rule; returns the chosen value as text."""
    report("a. HNSW efConstruction rule, uniform, M=32, 1 build thread")
    hnsw_seed = method_seeds(SEED).hnsw
    small = dataset("uniform", 20_000, 200)
    gt = compute_ground_truth(small.base, small.queries, K)
    results = {}
    for ef_construction in (40, 200):
        method = Hnsw(D, HnswParams(m=32, ef_construction=ef_construction, seed=hnsw_seed))
        seconds_20k = build(method, small)
        method.set_knob("efSearch", 64)
        recall = recall_at_k(method.search(small.queries, K), gt.ids)
        big = dataset("uniform", 100_000, 10)
        seconds_100k = build(Hnsw(D, HnswParams(32, ef_construction, hnsw_seed)), big)
        # Two projections to 1M; the rule uses the larger one.
        exponent = math.log(seconds_100k / seconds_20k) / math.log(100_000 / 20_000)
        power_law = seconds_100k * (N_1M / 100_000) ** exponent
        n_log_n = seconds_100k * (N_1M * math.log(N_1M)) / (100_000 * math.log(100_000))
        projected_minutes = max(power_law, n_log_n) / 60
        results[ef_construction] = (recall, projected_minutes)
        report(f"   efConstruction={ef_construction:3d}: recall@10 at efSearch=64 = {recall:.4f};"
               f" build {seconds_20k:.1f} s at 20k, {seconds_100k:.1f} s at 100k"
               f" (n^{exponent:.2f}); 1M projected {power_law / 60:.1f} min (power law),"
               f" {n_log_n / 60:.1f} min (n log n)")  # fmt: skip
    gain = results[200][0] - results[40][0]
    fits = results[200][1] < BUILD_LIMIT_MINUTES
    chosen = "200" if gain > RECALL_GAIN_NEEDED and fits else "40"
    report(
        f"   rule: gain {gain:+.4f} (needs > {RECALL_GAIN_NEEDED}), projected 1M build at 200 ="
        f" {results[200][1]:.1f} min (needs < {BUILD_LIMIT_MINUTES}) -> efConstruction = {chosen}"
    )
    report()
    return chosen


def section_b() -> None:
    """Recall at nprobe = nlist and memory for three values of m."""
    report("b. PQ sensitivity, clustered n=20,000, 200 queries, nbits=8, nprobe = nlist")
    data = dataset("clustered", 20_000, 200)
    gt = compute_ground_truth(data.base, data.queries, K)
    seeds = method_seeds(SEED)
    nlist = default_nlist(20_000)
    report("   m   bytes/code  recall@10   memory MB   serialized MB   table MB")
    for m in (8, 16, 32):
        method = IvfPq(D, IvfPqParams(nlist=nlist, m=m, seed=seeds.kmeans, pq_seed=seeds.pq))
        build(method, data)
        method.set_knob("nprobe", nlist)
        recall = recall_at_k(method.search(data.queries, K), gt.ids)
        report(f"   {m:2d}  {m:10d}  {recall:9.4f}  {method.memory_bytes() / BYTES_PER_MB:10.2f}"
               f"  {method.serialized_bytes() / BYTES_PER_MB:14.2f}"
               f"  {method.rebuilt_at_load_bytes() / BYTES_PER_MB:9.2f}")  # fmt: skip
    report()


def section_c() -> None:
    """Identical coarse centroids for IVF-Flat and IVF+PQ at n=100,000."""
    report("c. Coarse centroids, clustered n=100,000, same training sample and seed")
    data = dataset("clustered", 100_000, 10)
    seeds = method_seeds(SEED)
    nlist = default_nlist(100_000)
    flat = IvfFlat(D, IvfFlatParams(nlist=nlist, seed=seeds.kmeans))
    pq = IvfPq(D, IvfPqParams(nlist=nlist, seed=seeds.kmeans, pq_seed=seeds.pq))
    for method in (flat, pq):
        method.train(data.train)
    a = flat.faiss_index().quantizer.reconstruct_n(0, nlist)
    b = pq.faiss_index().quantizer.reconstruct_n(0, nlist)
    report(f"   nlist={nlist}, train_size={len(data.train):,}: identical {np.array_equal(a, b)},"
           f" max abs difference {np.abs(a - b).max():.2e}")  # fmt: skip
    report()


def arithmetic_bytes(n: int, nlist: int, m: int = 16) -> dict[str, tuple[int, str]]:
    """Predicted in-RAM bytes per method at n, d=128, with how each is made up."""
    vectors, ids, centroids = n * D * 4, n * 8, nlist * D * 4
    codebooks, table = m * 256 * (D // m) * 4, nlist * m * 256 * 4
    pq = n * m + ids + centroids + codebooks + table
    hnsw_per_vector = D * 4 + 2 * 32 * 4 + 32 * 4 / 31 + 8 + 4  # vector, links, offset, level
    return {
        "exact": (vectors, "n*d*4"),
        "ivf_flat": (vectors + ids + centroids, "n*(4d+8) + nlist*d*4"),
        "ivf_pq": (pq, "n*(m+8) + nlist*d*4 + codebooks + table nlist*m*256*4"),
        "ivf_pq_rerank": (pq + vectors, "ivf_pq + n*d*4 (flat copy)"),
        "hnsw": (round(n * hnsw_per_vector), "n*(512 + 2M*4 + upper links + 12)"),
    }


def section_d() -> None:
    """Measured memory from the 100k CSV against the arithmetic."""
    n = 100_000
    path = Path("results") / f"clustered_n{n}" / f"clustered_n{n}_d{D}_k{K}.csv"
    report(f"d. Memory at n={n:,}, clustered, from {path}")
    if not path.exists():
        report("   no CSV; run the benchmark at n=100,000 on clustered data first")
        return
    with path.open() as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}
    report("   method          arithmetic MB  measured MB  serialized MB   gap %   arithmetic")
    for method, (expected, how) in arithmetic_bytes(n, default_nlist(n)).items():
        if method not in rows:
            continue
        measured = float(rows[method]["memory_mb"])
        serialized = float(rows[method]["serialized_mb"])
        gap = (measured - expected / BYTES_PER_MB) / measured
        report(f"   {method:14s} {expected / BYTES_PER_MB:13.2f} {measured:12.2f}"
               f" {serialized:14.2f} {gap:7.2%}   {how}")  # fmt: skip
    report()


def main() -> None:
    """Run the chosen sections (all by default); save the output only for a full run."""
    sections = {"a": section_a, "b": section_b, "c": section_c, "d": section_d}
    chosen = sys.argv[1:] or list(sections)
    report("faiss and numpy as in env.json; threads 1; seed 0")
    report()
    for letter in chosen:
        sections[letter]()
    if chosen == list(sections):
        OUTPUT.write_text("\n".join(LINES) + "\n")
        print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
