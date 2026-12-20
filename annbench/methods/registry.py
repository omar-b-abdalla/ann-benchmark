"""Which AnnMethod class and build parameters each --methods name uses.

Adding a method means one entry in method_entries() and its name in annbench/names.py (which
the command line reads without importing numpy); tests/test_registry.py fails if the two
lists differ (D41).
"""

from dataclasses import dataclass

from annbench.datasets import STREAM_METHODS, make_streams
from annbench.methods.base import AnnMethod
from annbench.methods.exact import ExactParams, ExactScan
from annbench.methods.hnsw import Hnsw, HnswParams
from annbench.methods.ivf import IvfFlat, IvfFlatParams
from annbench.methods.ivf_pq import IvfPq, IvfPqParams
from annbench.methods.ivf_pq_rerank import IvfPqRerank, IvfPqRerankParams
from annbench.methods.lsh import Lsh, LshParams, LshUncentred

SEED_UPPER = 2**31 - 1  # FAISS seeds are C ints


@dataclass(frozen=True)
class MethodEntry:
    """A method class together with the parameters it is built with.

    Attributes:
        cls: The AnnMethod subclass.
        params: Its frozen parameters dataclass (D10).
    """

    cls: type[AnnMethod]
    params: object


@dataclass(frozen=True)
class MethodSeeds:
    """Seeds of every random choice inside the methods, drawn from the methods stream.

    Attributes:
        lsh: LSH projection (D32).
        kmeans: Coarse k-means of all IVF methods (D32).
        pq: PQ k-means and FAISS's PQ training subsample (D40).
        hnsw: HNSW layer assignment (D40).
    """

    lsh: int
    kmeans: int
    pq: int
    hnsw: int


@dataclass(frozen=True)
class BuildConfig:
    """Build settings from the command line that the methods need.

    Attributes:
        nlist: IVF cells (D30).
        seed: The run's --seed.
        pq_m: PQ sub-quantizers (D35).
        pq_nbits: Bits per PQ code (D35).
        rerank_factor: Re-rank factor during the nprobe sweep (D36).
        rerank_nprobe: nprobe during the re-rank factor sweep (D36).
        hnsw_m: HNSW links per node (D37).
        hnsw_ef_construction: HNSW efConstruction (A42).
    """

    nlist: int
    seed: int
    pq_m: int = 16
    pq_nbits: int = 8
    rerank_factor: int = 10
    rerank_nprobe: int = 1
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200


def method_seeds(seed: int) -> MethodSeeds:
    """Draw the method seeds from the methods stream (D32, D40).

    The first two draws are the same as before PQ and HNSW were added, so LSH and IVF-Flat
    keep their seeds.

    Args:
        seed: The run's --seed.

    Returns:
        The seeds.
    """
    rng = make_streams(seed)[STREAM_METHODS]
    lsh, kmeans, pq, hnsw = (int(value) for value in rng.integers(0, SEED_UPPER, size=4))
    return MethodSeeds(lsh=lsh, kmeans=kmeans, pq=pq, hnsw=hnsw)


def method_entries(config: BuildConfig) -> dict[str, MethodEntry]:
    """The implemented methods with their build parameters for this run.

    Args:
        config: Build settings from the command line.

    Returns:
        Method name -> entry.
    """
    seeds = method_seeds(config.seed)
    pq = {"nlist": config.nlist, "m": config.pq_m, "nbits": config.pq_nbits,
          "seed": seeds.kmeans, "pq_seed": seeds.pq}  # fmt: skip
    return {
        "exact": MethodEntry(ExactScan, ExactParams()),
        "lsh": MethodEntry(Lsh, LshParams(seed=seeds.lsh)),
        "lsh_uncentred": MethodEntry(LshUncentred, LshParams(seed=seeds.lsh, centre=False)),
        "ivf_flat": MethodEntry(IvfFlat, IvfFlatParams(nlist=config.nlist, seed=seeds.kmeans)),
        "ivf_pq": MethodEntry(IvfPq, IvfPqParams(**pq)),
        "ivf_pq_rerank": MethodEntry(
            IvfPqRerank,
            IvfPqRerankParams(
                **pq, rerank_factor=config.rerank_factor, rerank_nprobe=config.rerank_nprobe
            ),
        ),
        "hnsw": MethodEntry(
            Hnsw,
            HnswParams(
                m=config.hnsw_m, ef_construction=config.hnsw_ef_construction, seed=seeds.hnsw
            ),
        ),
    }
