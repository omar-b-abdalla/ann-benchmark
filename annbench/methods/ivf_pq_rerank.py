"""IVF+PQ with exact re-ranking: FAISS IndexRefineFlat around the same IndexIVFPQ.

The IVF+PQ part is built exactly as in ivf_pq.py (same nlist, m, nbits, seeds and training
sample). IndexRefineFlat also keeps a flat copy of every full float32 vector. A search asks
IVF+PQ for factor x k candidates, computes their exact distances from the stored vectors, and
returns the k nearest. All of it happens inside one C++ search call.
"""

from dataclasses import dataclass

import faiss
import numpy as np

from annbench.methods.base import AnnMethod
from annbench.methods.ivf import nprobe_values
from annbench.methods.ivf_pq import check_pq_training_size, make_ivfpq

RERANK_FACTORS: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100)  # second sweep (D36)


@dataclass(frozen=True)
class IvfPqRerankParams:
    """Build parameters, plus the fixed value of each knob during the other knob's sweep.

    Attributes:
        nlist: Number of cells (D34).
        m: Number of sub-quantizers (D35).
        nbits: Bits per code.
        seed: Coarse k-means seed.
        pq_seed: PQ k-means seed.
        rerank_factor: Candidates = factor x k during the nprobe sweep (D36).
        rerank_nprobe: nprobe during the rerank_factor sweep (D36).
    """

    nlist: int
    m: int = 16
    nbits: int = 8
    seed: int = 0
    pq_seed: int = 0
    rerank_factor: int = 10
    rerank_nprobe: int = 1


class IvfPqRerank(AnnMethod):
    """IVF+PQ candidates re-ranked by exact distance; knobs nprobe and rerank_factor."""

    name = "ivf_pq_rerank"
    family = "compression + re-ranking"
    knob_names = ("nprobe", "rerank_factor")

    def __init__(self, d: int, params: IvfPqRerankParams) -> None:
        """Create an untrained IVF+PQ index wrapped by an exact re-ranking stage.

        Args:
            d: Vector dimension.
            params: Build parameters.
        """
        self.params = params
        self._ivfpq = make_ivfpq(d, params.nlist, params.m, params.nbits, params.seed,
                                 params.pq_seed)  # fmt: skip
        # IndexRefineFlat creates its own IndexFlat for the full vectors; add() fills both.
        self._index = faiss.IndexRefineFlat(self._ivfpq)
        self._index.k_factor = float(params.rerank_factor)

    def train(self, xt: np.ndarray) -> None:
        """Train the IVF+PQ part; the flat copy needs no training."""
        check_pq_training_size(len(xt), self.params.nbits)
        self._index.train(xt)

    def add(self, xb: np.ndarray) -> None:
        """Encode the vectors into IVF+PQ and also store them in full for re-ranking."""
        self._index.add(xb)

    @classmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """nprobe: 1 to nlist in powers of two; rerank_factor: 1 to 100.

        Raises:
            ValueError: For an unknown knob.
        """
        if not isinstance(params, IvfPqRerankParams):
            raise ValueError(f"{cls.name}: unexpected params {params!r}")
        if knob_name == "nprobe":
            return nprobe_values(params.nlist)
        if knob_name == "rerank_factor":
            return list(RERANK_FACTORS)
        raise ValueError(f"{cls.name} has no knob {knob_name!r}")

    @classmethod
    def fixed_knobs(cls, knob_name: str, params: object) -> dict[str, int]:
        """The nprobe sweep holds the factor at rerank_factor; the factor sweep holds nprobe."""
        if not isinstance(params, IvfPqRerankParams):
            raise ValueError(f"{cls.name}: unexpected params {params!r}")
        if knob_name == "nprobe":
            return {"rerank_factor": params.rerank_factor}
        return {"nprobe": params.rerank_nprobe}

    def set_knob(self, knob_name: str, value: int) -> None:
        """Set nprobe on the IVF+PQ part, or the number of candidates per result.

        Both are plain fields read by the next search; we never pass SearchParameters,
        which would replace k_factor with their own default of 1.

        Raises:
            ValueError: For an unknown knob or a value out of range.
        """
        if knob_name == "nprobe" and 1 <= value <= self.params.nlist:
            self._ivfpq.nprobe = value
        elif knob_name == "rerank_factor" and value >= 1:
            self._index.k_factor = float(value)
        else:
            raise ValueError(f"{self.name}: bad knob {knob_name}={value}")

    def search(self, xq: np.ndarray, k: int) -> np.ndarray:
        """One C++ call: IVF+PQ finds factor x k candidates, exact distances re-sort them."""
        _, ids = self._index.search(xq, k)
        return ids

    def faiss_index(self) -> faiss.Index:
        """Return the refine index: IVF+PQ plus the flat copy of the vectors."""
        return self._index

    def rebuilt_at_load_bytes(self) -> int:
        """The IVF+PQ precomputed table, rebuilt by FAISS at load (D39)."""
        return int(self._ivfpq.precomputed_table.nbytes())
