"""P3 part A: how FAISS IndexLSH, IndexIVFFlat and k-means behave.

Output saved to docs/p3_investigation.txt.

Usage:
    uv run python scripts/p3_investigate.py          # every section, saves the output file
    uv run python scripts/p3_investigate.py f g h    # only some sections, prints only

Sections:
  a. IndexLSH defaults and the projection matrix it draws (seed, shape, orthogonality).
  b. Centring on uniform and clustered data: FAISS defaults, mean subtraction, trained
     thresholds. Fraction of 1s per bit and recall@10 at n=20,000, 200 queries.
  c. k-means inside IndexIVFFlat: defaults, warnings, seed and thread reproducibility,
     training time for several (nlist, training size) pairs.
  d. The indexIVF_stats.ndis counter against the sizes of the probed lists.
  e. D25 re-check: read-only arrays in IndexLSH and IndexIVFFlat.
  f. CenteringTransform + IndexLSH inside IndexPreTransform vs. subtracting the mean in Python.
  g. Variant (a) on uniform data: bits that are almost constant (fraction of 1s < 0.05 or > 0.95).
  h. The LSH ceiling: recall@10 when the base is ranked by exact angle after centring.

This is an investigation of the library itself, so unlike the harness it imports faiss
directly. Everything runs with 1 thread.
"""

import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from annbench.threads import set_startup_threads

set_startup_threads(1)  # must run before numpy and faiss are imported (D27)

# The imports below come after the thread set-up on purpose.
import faiss  # noqa: E402
import numpy as np  # noqa: E402

from annbench.datasets import Dataset, DatasetSpec, load_dataset  # noqa: E402
from annbench.groundtruth import compute_ground_truth  # noqa: E402
from annbench.metrics import recall_at_k  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "p3_investigation.txt"
N_DEV = 20_000
N_QUERIES = 200
D = 128
K = 10
LSH_BITS = (64, 128, 256, 512, 1024)
LINES: list[str] = []


def report(line: str = "") -> None:
    """Print a line and keep it for the output file."""
    print(line)
    LINES.append(line)


def dev_dataset(name: str) -> Dataset:
    """The development dataset: n=20,000, 200 queries, training sample = all 20,000."""
    clustered = {"n_clusters": 100, "intrinsic_dim": 16, "noise": 0.1, "center_spread": 1.0}
    spec = DatasetSpec(
        name=name, n=N_DEV, n_queries=N_QUERIES, d=D, seed=0, train_size=N_DEV,
        **(clustered if name == "clustered" else {}),
    )  # fmt: skip
    return load_dataset(spec, Path("data/sift"))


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


def projection(index: faiss.IndexLSH) -> np.ndarray:
    """The (nbits, d) projection matrix of an IndexLSH, copied out of FAISS."""
    return faiss.vector_to_array(index.rrot.A).reshape(index.nbits, index.d).copy()


def section_a() -> None:
    """Defaults of IndexLSH and the structure of its random projection."""
    report("a. IndexLSH defaults and projection, d=128")
    index = faiss.IndexLSH(D, 256)
    report(
        f"   IndexLSH(128, 256): rotate_data={index.rotate_data} "
        f"train_thresholds={index.train_thresholds} is_trained={index.is_trained} "
        f"code_size={index.code_size} bytes"
    )
    same = np.array_equal(projection(faiss.IndexLSH(D, 256)), projection(faiss.IndexLSH(D, 256)))
    report(f"   two new IndexLSH(128, 256) have the identical matrix: {same} (seed fixed at 5)")
    rng = np.random.default_rng(0)
    gauss = rng.standard_normal((1024, D))
    unit = gauss / np.linalg.norm(gauss, axis=1, keepdims=True)
    gauss_cos = np.abs(unit @ unit.T)[np.triu_indices(1024, 1)]
    report("   rows = hyperplane normals; |cos| = absolute cosine between two different rows")
    report("   nbits  row norm min/med/max   |cos| median / max   A^T A = I")
    for nbits in LSH_BITS:
        a = projection(faiss.IndexLSH(D, nbits))
        norms = np.linalg.norm(a, axis=1)
        cos = np.abs((a @ a.T) / np.outer(norms, norms))[np.triu_indices(nbits, 1)]
        tight = np.allclose(a.T @ a, np.eye(D), atol=1e-4)
        report(
            f"   {nbits:5d}  {norms.min():.3f}/{np.median(norms):.3f}/{norms.max():.3f}"
            f"      {np.median(cos):.3f} / {cos.max():.3f}        {tight}"
        )
    report(
        f"   reference, 1024 independent Gaussian rows: |cos| median {np.median(gauss_cos):.3f}"
        f" / max {gauss_cos.max():.3f}"
    )
    a256, a512 = projection(faiss.IndexLSH(D, 256)), projection(faiss.IndexLSH(D, 512))
    report(f"   256-bit rows equal the first 256 rows of the 512-bit matrix: "
           f"{np.allclose(a256, a512[:256])}")  # fmt: skip
    reseeded = faiss.IndexLSH(D, 256)
    reseeded.rrot.init(7)
    report(f"   rrot.init(7) after construction changes the matrix: "
           f"{not np.array_equal(projection(reseeded), a256)}")  # fmt: skip
    try:
        faiss.IndexLSH(D, 256, False)
        report("   rotate_data=False with nbits > d: accepted")
    except RuntimeError as error:
        report(f"   rotate_data=False with nbits > d: error ({str(error).splitlines()[-1][:60]})")
    report()


def lsh_variant(variant: str, nbits: int, data: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Encode and search one LSH variant; returns (fraction of 1s per bit, found ids)."""
    base, queries = data.base, data.queries
    index = faiss.IndexLSH(D, nbits, True, variant == "c")
    if variant == "b":
        mean = data.train.mean(axis=0, dtype=np.float64).astype(np.float32)
        base, queries = base - mean, queries - mean
    index.train(data.train)
    index.add(base)
    codes = index.sa_encode(base)
    bits = np.unpackbits(codes, axis=1, bitorder="little")[:, :nbits]
    _, ids = index.search(queries, K)
    return bits.mean(axis=0), ids


def section_b() -> None:
    """The three centring variants on uniform and clustered data."""
    report("b. LSH centring, n=20,000, 200 queries, recall@10")
    report("   (a) FAISS defaults  (b) subtract the training-sample mean  (c) train_thresholds")
    for name in ("uniform", "clustered", "sift1m"):
        if name == "sift1m" and not Path("data/sift/sift_base.fvecs").exists():
            continue
        data = dev_dataset(name)
        gt = compute_ground_truth(data.base, data.queries, K)
        mean_norm = np.linalg.norm(data.train.mean(axis=0))
        spread = np.sqrt(((data.train - data.train.mean(axis=0)) ** 2).sum(axis=1).mean())
        report(f"   {name}: |mean| = {mean_norm:.2f}, rms distance to the mean = {spread:.2f}")
        report("   nbits  variant  fraction of 1s per bit min/median/max   recall@10")
        for nbits in LSH_BITS:
            for variant in ("a", "b", "c"):
                ones, ids = lsh_variant(variant, nbits, data)
                report(
                    f"   {nbits:5d}    ({variant})     {ones.min():.3f} / {np.median(ones):.3f}"
                    f" / {ones.max():.3f}            {recall_at_k(ids, gt.ids):.4f}"
                )
        report()


def ivf_index(nlist: int, seed: int) -> faiss.IndexIVFFlat:
    """An untrained IndexIVFFlat with a flat L2 quantizer and the given k-means seed."""
    index = faiss.IndexIVFFlat(faiss.IndexFlatL2(D), D, nlist)
    index.cp.seed = seed
    return index


def centroids(index: faiss.IndexIVFFlat) -> np.ndarray:
    """The trained centroids of an IVF index."""
    return index.quantizer.reconstruct_n(0, index.nlist)


def section_c() -> None:
    """k-means defaults, warnings, reproducibility and training time."""
    report("c. k-means inside IndexIVFFlat")
    index = ivf_index(64, 1234)
    cp = index.cp
    report(
        f"   index.cp: niter={cp.niter} nredo={cp.nredo} seed={cp.seed} "
        f"min_points_per_centroid={cp.min_points_per_centroid} "
        f"max_points_per_centroid={cp.max_points_per_centroid}"
    )
    report(f"   faiss.Clustering defaults: niter={faiss.ClusteringParameters().niter}")
    rng = np.random.default_rng(1)
    x = rng.random((70_000, D), dtype=np.float32)
    few = capture_stderr(lambda: ivf_index(1024, 1).train(x[:20_000]))
    report(f"   nlist=1024, 20,000 points: stderr = {few!r}")
    many = capture_stderr(lambda: ivf_index(64, 1).train(x[:20_000]))
    report(f"   nlist=64, 20,000 points (> 256 x 64 = 16,384): stderr = {many!r}")
    try:
        ivf_index(1024, 1).train(x[:1000])
        report("   nlist=1024, 1,000 points: accepted")
    except RuntimeError as error:
        report(f"   nlist=1024, 1,000 points: error ({str(error).splitlines()[-1][:70]})")
    runs = {}
    for label, seed, threads in (("A", 5, 1), ("B", 5, 1), ("C", 6, 1), ("D", 5, 4)):
        faiss.omp_set_num_threads(threads)
        index = ivf_index(64, seed)
        index.train(x[:20_000])  # subsampled to 16,384 inside FAISS
        runs[label] = centroids(index)
    faiss.omp_set_num_threads(1)
    report(f"   seed 5 twice -> identical centroids: {np.array_equal(runs['A'], runs['B'])}")
    differ = not np.array_equal(runs["A"], runs["C"])
    report(f"   seed 5 vs seed 6 -> different centroids: {differ}")
    report(f"   seed 5, 1 vs 4 threads -> identical centroids: "
           f"{np.array_equal(runs['A'], runs['D'])}"
           f" (max abs difference {np.abs(runs['A'] - runs['D']).max():.2e})")  # fmt: skip
    report("   training time, 1 thread, uniform data, 10 iterations")
    report("   nlist  train_size    points/centroid  train_seconds")
    big = np.random.default_rng(2).random((1_048_576, D), dtype=np.float32)
    for nlist, train_size in (
        (512, 20_000), (1024, 65_536), (1024, 100_000),
        (4096, 159_744), (4096, 262_144), (4096, 1_000_000), (4096, 1_048_576),
    ):  # fmt: skip
        index = ivf_index(nlist, 1234)
        start = time.perf_counter()
        capture_stderr(lambda index=index, train_size=train_size: index.train(big[:train_size]))
        seconds = time.perf_counter() - start
        report(f"   {nlist:5d}  {train_size:9,d}  {train_size / nlist:8.1f}         {seconds:8.2f}")
    report()


def section_d() -> None:
    """Compare the ndis counter of indexIVF_stats against the summed sizes of the probed lists."""
    report("d. indexIVF_stats.ndis vs summed sizes of the probed lists, clustered n=20,000")
    data = dev_dataset("clustered")
    nlist = 128
    index = ivf_index(nlist, 1234)
    index.train(data.train)
    index.add(data.base)
    sizes = np.array([index.invlists.list_size(i) for i in range(nlist)])
    report(f"   nlist={nlist}; list sizes min/median/max {sizes.min()}/{int(np.median(sizes))}"
           f"/{sizes.max()}")  # fmt: skip
    report("   nprobe  ndis (counter)  sum of probed list sizes  ndis/(nq*n)  nprobe/nlist")
    for nprobe in (1, 4, 16, 128):
        index.nprobe = nprobe
        _, probed = index.quantizer.search(data.queries, nprobe)
        expected = int(sizes[probed].sum())
        stats = faiss.cvar.indexIVF_stats
        stats.reset()
        for i in range(N_QUERIES):
            index.search(data.queries[i : i + 1], K)
        fraction = stats.ndis / (N_QUERIES * N_DEV)
        report(f"   {nprobe:6d}  {stats.ndis:14,d}  {expected:24,d}  {fraction:11.4f}"
               f"  {nprobe / nlist:12.4f}")  # fmt: skip
    report()


def section_e() -> None:
    """Read-only arrays through IndexLSH and IndexIVFFlat: no copy, no change, same results."""
    report("e. D25 re-check: read-only float32 arrays (dataset arrays are read-only)")
    data = dev_dataset("uniform")
    query = data.queries[3:4]
    report(f"   base writeable={data.base.flags.writeable}, query slice C-contiguous="
           f"{query.flags.c_contiguous}, np.ascontiguousarray(slice) is slice: "
           f"{np.ascontiguousarray(query, dtype=np.float32) is query}")  # fmt: skip
    before = [a.tobytes() for a in (data.train, data.base, data.queries)]
    for label, make in (
        ("IndexLSH(256, thresholds)", lambda: faiss.IndexLSH(D, 256, True, True)),
        ("IndexIVFFlat(nlist=128)", lambda: ivf_index(128, 1234)),
    ):
        read_only, writable = make(), make()
        read_only.train(data.train)
        read_only.add(data.base)
        writable.train(data.train.copy())
        writable.add(data.base.copy())
        if hasattr(read_only, "nprobe"):
            read_only.nprobe = writable.nprobe = 8
        ids_ro = np.vstack([read_only.search(data.queries[i : i + 1], K)[1] for i in range(50)])
        ids_rw = np.vstack([writable.search(data.queries[i : i + 1].copy(), K)[1]
                            for i in range(50)])  # fmt: skip
        report(f"   {label}: train/add/search accepted read-only input; "
               f"same ids as writable copies: {np.array_equal(ids_ro, ids_rw)}")  # fmt: skip
    after = [a.tobytes() for a in (data.train, data.base, data.queries)]
    report(f"   input arrays unchanged afterwards: {before == after}")
    report()


def section_f() -> None:
    """CenteringTransform inside FAISS against the Python mean subtraction of variant (b)."""
    report("f. CenteringTransform + IndexLSH (IndexPreTransform) vs Python mean subtraction")
    data = dev_dataset("uniform")
    gt = compute_ground_truth(data.base, data.queries, K)
    centering = faiss.CenteringTransform(D)
    index = faiss.IndexPreTransform(centering, faiss.IndexLSH(D, 256))
    index.train(data.train)
    index.add(data.base)
    _, ids = index.search(data.queries, K)
    faiss_mean = faiss.vector_to_array(centering.mean)
    our_mean = data.train.mean(axis=0, dtype=np.float64)
    report(
        f"   CenteringTransform exists; mean length {faiss_mean.size}; "
        f"max |FAISS mean - training-sample mean| = {np.abs(faiss_mean - our_mean).max():.2e}"
    )
    _, python_ids = lsh_variant("b", 256, data)
    report(
        f"   recall@10 at 256 bits: IndexPreTransform {recall_at_k(ids, gt.ids):.4f}, "
        f"Python subtraction {recall_at_k(python_ids, gt.ids):.4f}; "
        f"identical ids: {np.array_equal(ids, python_ids)}"
    )
    report()


def section_g() -> None:
    """Count the almost-constant bits of the FAISS defaults on uniform data."""
    report("g. Variant (a), uniform n=20,000: bits with fraction of 1s < 0.05 or > 0.95")
    data = dev_dataset("uniform")
    for nbits in LSH_BITS:
        ones, _ = lsh_variant("a", nbits, data)
        low, high = int((ones < 0.05).sum()), int((ones > 0.95).sum())
        report(
            f"   {nbits:5d} bits: {low} below 0.05, {high} above 0.95, "
            f"{low + high} of {nbits} ({(low + high) / nbits:.1%}) almost constant"
        )
    report()


def section_h() -> None:
    """Recall@10 of an exact angular ranking: the limit of LSH with infinitely many bits."""
    report("h. LSH ceiling: rank the base by cosine, n=20,000, 200 queries, recall@10")
    report("   dataset    centred cosine   uncentred cosine")
    for name in ("uniform", "clustered", "sift1m"):
        if name == "sift1m" and not Path("data/sift/sift_base.fvecs").exists():
            continue
        data = dev_dataset(name)
        gt = compute_ground_truth(data.base, data.queries, K)
        recalls = []
        for mean in (data.train.mean(axis=0, dtype=np.float64), np.zeros(D)):
            base = data.base.astype(np.float64) - mean
            queries = data.queries.astype(np.float64) - mean
            base /= np.linalg.norm(base, axis=1, keepdims=True)
            queries /= np.linalg.norm(queries, axis=1, keepdims=True)
            similarity = queries @ base.T
            top = np.argsort(-similarity, axis=1, kind="stable")[:, :K]
            recalls.append(recall_at_k(top.astype(np.int64), gt.ids))
        report(f"   {name:10s} {recalls[0]:14.4f}   {recalls[1]:16.4f}")
    report()


def main() -> None:
    """Run every section and save the output."""
    report(f"faiss {faiss.__version__}, numpy {np.__version__}, threads 1")
    report()
    sections = {
        "a": section_a, "b": section_b, "c": section_c, "d": section_d,
        "e": section_e, "f": section_f, "g": section_g, "h": section_h,
    }  # fmt: skip
    chosen = sys.argv[1:] or list(sections)
    for letter in chosen:
        sections[letter]()
    if chosen != list(sections):
        print("\nsubset of sections run; output file not written", file=sys.stderr)
        return
    OUTPUT.write_text("\n".join(LINES) + "\n")
    print(f"\nsaved to {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
