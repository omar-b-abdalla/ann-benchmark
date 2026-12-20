"""IVF with product quantization: FAISS IndexIVFPQ with a flat L2 coarse quantizer.

train() runs k-means for the nlist cells (same as IVF-Flat), then trains the product
quantizer on the residuals x - centroid of the training sample. add() stores each vector as
an m-byte code of its residual in the list of its nearest cell. search() finds the nprobe
nearest cells and estimates the distance to every code in them from lookup tables; there is
no exact distance, so recall stays below 1.0 even when every cell is probed.
"""

from dataclasses import dataclass

import faiss
import numpy as np

from annbench.methods.base import AnnMethod
from annbench.methods.ivf import nprobe_values


@dataclass(frozen=True)
class IvfPqParams:
    """Build parameters of the IVF+PQ index.

    Attributes:
        nlist: Number of cells, from the P3 rule (D30, D34).
        m: Number of sub-quantizers; each vector becomes m codes (D35).
        nbits: Bits per code; 8 gives 256 centroids per sub-quantizer.
        seed: Coarse k-means seed, the same one IVF-Flat uses (D32).
        pq_seed: Seed of the PQ k-means and of FAISS's PQ training subsample (D40).
    """

    nlist: int
    m: int = 16
    nbits: int = 8
    seed: int = 0
    pq_seed: int = 0


def make_ivfpq(d: int, nlist: int, m: int, nbits: int, seed: int, pq_seed: int) -> faiss.Index:
    """Create an untrained IndexIVFPQ; shared by IVF+PQ and IVF+PQ+rerank.

    Args:
        d: Vector dimension.
        nlist: Number of cells.
        m: Number of sub-quantizers; must divide d.
        nbits: Bits per sub-quantizer code.
        seed: Coarse k-means seed.
        pq_seed: PQ k-means seed.

    Returns:
        The index, with its coarse quantizer attached (kept alive by FAISS's Python wrapper).

    Raises:
        ValueError: If m does not divide d.
    """
    if d % m != 0:
        raise ValueError(f"--pq-m {m} must divide d={d} (each sub-vector has d/m dimensions)")
    index = faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, nlist, m, nbits)
    index.cp.seed = seed  # coarse k-means, as in IVF-Flat
    index.pq.cp.seed = pq_seed  # the m sub-quantizer k-means runs
    return index


def check_pq_training_size(n_train: int, nbits: int) -> None:
    """Refuse a training sample too small for 2^nbits centroids per sub-quantizer.

    FAISS would stop with a C++ error; this gives the reason in our own words. Between 256
    and 9,984 points FAISS trains but prints a warning, which we leave on stderr (D35).

    Args:
        n_train: Training-sample size.
        nbits: Bits per code.

    Raises:
        ValueError: If n_train < 2^nbits.
    """
    if n_train < 2**nbits:
        raise ValueError(
            f"PQ needs at least {2**nbits} training points for {nbits}-bit codes, got {n_train}"
        )


class IvfPq(AnnMethod):
    """IVF+PQ; the knob nprobe is the number of cells scanned per query."""

    name = "ivf_pq"
    family = "partitioning + compression"
    knob_names = ("nprobe",)

    def __init__(self, d: int, params: IvfPqParams) -> None:
        """Create an untrained index.

        Args:
            d: Vector dimension.
            params: Build parameters.
        """
        self.params = params
        self._index = make_ivfpq(d, params.nlist, params.m, params.nbits, params.seed,
                                 params.pq_seed)  # fmt: skip

    def train(self, xt: np.ndarray) -> None:
        """Coarse k-means, then PQ k-means on the residuals; builds the precomputed table."""
        check_pq_training_size(len(xt), self.params.nbits)
        self._index.train(xt)

    def add(self, xb: np.ndarray) -> None:
        """Encode each residual into m bytes and append it, with id i, to its cell's list."""
        self._index.add(xb)

    @classmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """Values of nprobe: 1 to nlist in powers of two.

        Raises:
            ValueError: If knob_name is not "nprobe".
        """
        if knob_name != "nprobe" or not isinstance(params, IvfPqParams):
            raise ValueError(f"{cls.name} has no knob {knob_name!r} for {params!r}")
        return nprobe_values(params.nlist)

    def set_knob(self, knob_name: str, value: int) -> None:
        """Set the number of cells probed by the next search.

        Raises:
            ValueError: If knob_name is not "nprobe" or value is outside 1..nlist.
        """
        if knob_name != "nprobe" or not 1 <= value <= self.params.nlist:
            raise ValueError(f"{self.name}: bad knob {knob_name}={value}")
        self._index.nprobe = value

    def search(self, xq: np.ndarray, k: int) -> np.ndarray:
        """One C++ call: nearest cells, then table-based distances to their codes."""
        _, ids = self._index.search(xq, k)
        return ids

    def faiss_index(self) -> faiss.Index:
        """Return the IVF+PQ index; its serialization holds centroids, codebooks and codes."""
        return self._index

    def rebuilt_at_load_bytes(self) -> int:
        """The precomputed table (nlist x m x 256 floats), rebuilt by FAISS at load (D39)."""
        return int(self._index.precomputed_table.nbytes())
