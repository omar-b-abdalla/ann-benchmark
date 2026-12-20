"""P4 part 1: how FAISS IndexIVFPQ, IndexRefineFlat and IndexHNSWFlat behave.

Output saved to docs/p4_investigation.txt.

Usage:
    uv run python scripts/p4_investigate.py

Sections (letters follow the P4 prompt):
  a. IVFPQ precomputed table: is it built, how big, is it in the serialized size.
  c. PQ training: FAISS warning and error thresholds for 256 centroids per sub-quantizer.
  d. Coarse centroids of IVFPQ vs IVFFlat with the same sample and seed (n=20,000).
  e. HNSW storage: link slots per level, unused slots, bytes per vector.
  f. HNSW defaults, and search with efSearch < k.
  g. HNSW determinism: two builds with 4 threads, and 1 vs 4 threads.

This is an investigation of the library itself, so it imports faiss directly. Searches run
with 1 thread; section g changes the FAISS thread count only for the builds it compares.
"""

import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import faiss  # noqa: E402
import numpy as np  # noqa: E402

from annbench.datasets import DatasetSpec, load_dataset  # noqa: E402
from annbench.sizing import default_nlist, default_train_size  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p4_investigation.txt"
D = 128
M_PQ = 16
N_DEV = 20_000
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def capture_stderr(fn: Callable[[], object]) -> str:
    """Run fn and return what C code wrote to file descriptor 2 (FAISS warnings use fprintf)."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            fn()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        return tmp.read().strip()


def ivfpq(nlist: int, seed: int = 1234) -> faiss.IndexIVFPQ:
    """An untrained IVFPQ index, m=16 sub-quantizers of 8 bits, flat L2 quantizer."""
    index = faiss.IndexIVFPQ(faiss.IndexFlatL2(D), D, nlist, M_PQ, 8)
    index.cp.seed = seed
    return index


def section_a() -> None:
    """The per-index precomputed table of IVFPQ."""
    report("a. IVFPQ precomputed table (L2, by_residual)")
    x = np.random.default_rng(0).random((N_DEV, D), dtype=np.float32)
    index = ivfpq(64)
    report(f"   before train: use_precomputed_table={index.use_precomputed_table}, "
           f"by_residual={index.by_residual}")  # fmt: skip
    index.train(x)
    index.add(x)
    floats = index.precomputed_table.size()
    report(f"   after train: use_precomputed_table={index.use_precomputed_table}, table "
           f"{floats:,} floats = nlist*m*256 = {64 * M_PQ * 256:,}")  # fmt: skip
    serialized = faiss.serialize_index(index).nbytes
    loaded = faiss.deserialize_index(faiss.serialize_index(index))
    loaded_floats = faiss.downcast_index(loaded).precomputed_table.size()
    report(
        f"   serialized {serialized:,} bytes; table alone would be {floats * 4:,} bytes, "
        f"so it is not in the file; after deserialize the table has {loaded_floats:,} floats"
    )
    for nlist in (1024, 4096):
        table_mb = nlist * M_PQ * 256 * 4 / 2**20
        report(f"   nlist={nlist}: table = {nlist}*16*256*4 bytes = {table_mb:.1f} MB of RAM "
               f"not counted by the serialized size")  # fmt: skip
    report()


def section_c() -> None:
    """Warning and error thresholds of PQ training (256 centroids per sub-quantizer)."""
    report("c. PQ training thresholds (nlist=16 so the coarse k-means is never the limit)")
    x = np.random.default_rng(1).random((70_000, D), dtype=np.float32)
    for n_train in (200, 300, 9_000, 9_984, 65_536, 70_000):
        index = ivfpq(16)
        try:
            err = capture_stderr(lambda index=index, n=n_train: index.train(x[:n]))
            report(f"   {n_train:6,d} points: trained; stderr = {err[:110]!r}")
        except RuntimeError as error:
            report(f"   {n_train:6,d} points: error ({str(error).splitlines()[-1][:90]})")
    report(
        f"   train_encoder_num_vectors() = {ivfpq(16).train_encoder_num_vectors():,} "
        f"(PQ trains on at most this many residuals; FAISS subsamples above it)"
    )
    for n in (20_000, 100_000, 1_000_000):
        size = default_train_size(n, default_nlist(n))
        report(f"   our sample at n={n:>9,d}: {size:,} points = {size / 256:.0f} per PQ centroid")
    report()


def section_d() -> None:
    """Same sample and seed: are IVFPQ's coarse centroids those of IVFFlat?"""
    report("d. Coarse centroids: IVFPQ vs IVFFlat, clustered n=20,000, same sample and seed")
    spec = DatasetSpec("clustered", N_DEV, 10, D, 0, N_DEV, 100, 16, 0.1, 1.0)
    data = load_dataset(spec)
    nlist = default_nlist(N_DEV)
    flat = faiss.IndexIVFFlat(faiss.IndexFlatL2(D), D, nlist)
    flat.cp.seed = 77
    flat.train(data.train)
    pq = ivfpq(nlist, seed=77)
    capture_stderr(lambda: pq.train(data.train))
    c_flat = flat.quantizer.reconstruct_n(0, nlist)
    c_pq = pq.quantizer.reconstruct_n(0, nlist)
    report(
        f"   nlist={nlist}: identical centroids {np.array_equal(c_flat, c_pq)}, "
        f"max abs difference {np.abs(c_flat - c_pq).max():.2e}; "
        f"niter IVFFlat {flat.cp.niter}, IVFPQ {pq.cp.niter}, PQ {pq.pq.cp.niter}"
    )
    report()


def hnsw_index(m: int = 32) -> faiss.IndexHNSWFlat:
    """An empty HNSW index over full float32 vectors."""
    return faiss.IndexHNSWFlat(D, m)


def section_e() -> None:
    """Link slots per level, unused slots, and bytes per vector of HNSW."""
    report("e. HNSW storage, M=32, uniform n=20,000")
    index = hnsw_index()
    hnsw = index.hnsw
    report(f"   link slots per level: level 0 {hnsw.nb_neighbors(0)}, level 1 "
           f"{hnsw.nb_neighbors(1)}, level 2 {hnsw.nb_neighbors(2)}")  # fmt: skip
    x = np.random.default_rng(2).random((N_DEV, D), dtype=np.float32)
    index.add(x)
    neighbors = faiss.vector_to_array(hnsw.neighbors)
    levels = faiss.vector_to_array(hnsw.levels)
    report(
        f"   neighbors dtype {neighbors.dtype} ({neighbors.itemsize} bytes per link); "
        f"{neighbors.size:,} slots, {(neighbors == -1).mean():.1%} unused (-1)"
    )
    report(
        f"   nodes above level 0: {(levels > 1).mean():.4f} (expected 1/M = {1 / 32:.4f}); "
        f"max level {hnsw.max_level}"
    )
    serialized = faiss.serialize_index(index).nbytes
    per_vector = serialized / N_DEV
    upper = (neighbors.size - N_DEV * 64) / N_DEV
    report(
        f"   serialized {serialized:,} bytes = {per_vector:.1f} per vector: vector 512 + "
        f"level-0 links 256 + upper links {4 * upper:.1f} + offsets 8 + level 4 "
        f"= {512 + 256 + 4 * upper + 12:.1f}"
    )
    report()


def section_f() -> None:
    """HNSW defaults, and efSearch below k."""
    report("f. HNSW defaults and efSearch < k")
    index = hnsw_index()
    report(f"   efConstruction={index.hnsw.efConstruction}, efSearch={index.hnsw.efSearch}")
    x = np.random.default_rng(3).random((5_000, D), dtype=np.float32)
    index.add(x)
    index.hnsw.efSearch = 1
    _, ids = index.search(x[:20], 10)
    report(
        f"   efSearch=1, k=10: all 10 results filled: {bool((ids >= 0).all())} "
        f"(consistent with ef = max(efSearch, k))"
    )
    report()


def section_g() -> None:
    """Do HNSW builds with several threads give the same graph every time?"""
    report("g. HNSW determinism, uniform n=20,000, M=32")
    x = np.random.default_rng(4).random((N_DEV, D), dtype=np.float32)
    graphs = {}
    for label, threads in (("4 threads, run 1", 4), ("4 threads, run 2", 4), ("1 thread", 1)):
        faiss.omp_set_num_threads(threads)
        index = hnsw_index()
        index.add(x)
        graphs[label] = faiss.vector_to_array(index.hnsw.neighbors).copy()
    faiss.omp_set_num_threads(1)
    first = graphs["4 threads, run 1"]
    for label in ("4 threads, run 2", "1 thread"):
        same = np.array_equal(first, graphs[label])
        report(f"   4 threads run 1 vs {label}: identical neighbor arrays {same}")
    report()


def main() -> None:
    """Run every section and save the output."""
    report(f"faiss {faiss.__version__}, numpy {np.__version__}")
    report()
    for section in (section_a, section_c, section_d, section_e, section_f, section_g):
        section()
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
