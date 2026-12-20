"""Inverted file over full vectors: FAISS IndexIVFFlat with a flat L2 coarse quantizer.

train() runs k-means on the training sample to place nlist centroids. add() puts each vector
into the list of its nearest centroid, stored as full float32 values. search() finds the
nprobe centroids nearest to the query, then compares the query with every vector in those
lists.
"""

from dataclasses import dataclass

import faiss
import numpy as np

from annbench.methods.base import AnnMethod


@dataclass(frozen=True)
class IvfFlatParams:
    """Build parameters of the IVF index.

    Attributes:
        nlist: Number of cells (k-means centroids), from the rule in annbench.sizing (D30)
            or --nlist.
        seed: k-means seed, from the methods stream (D32).
    """

    nlist: int
    seed: int = 0


def nprobe_values(nlist: int) -> list[int]:
    """Powers of two from 1 up to nlist, plus nlist itself when it is not a power of two.

    Args:
        nlist: Number of cells.

    Returns:
        Increasing nprobe values; the last one probes every cell, so recall is exact.
    """
    values = []
    nprobe = 1
    while nprobe < nlist:
        values.append(nprobe)
        nprobe *= 2
    values.append(nlist)
    return values


class IvfFlat(AnnMethod):
    """IVF over full vectors; the knob nprobe is the number of cells scanned per query."""

    name = "ivf_flat"
    family = "partitioning"
    knob_names = ("nprobe",)

    def __init__(self, d: int, params: IvfFlatParams) -> None:
        """Create an untrained index with nlist cells.

        Args:
            d: Vector dimension.
            params: Build parameters.
        """
        self.params = params
        # The quantizer holds the centroids and answers "which cells are nearest?".
        self._quantizer = faiss.IndexFlatL2(d)
        self._index = faiss.IndexIVFFlat(self._quantizer, d, params.nlist)
        # cp = the k-means settings IndexIVF uses in train(); FAISS's default seed is 1234.
        self._index.cp.seed = params.seed

    def train(self, xt: np.ndarray) -> None:
        """Run k-means on the training sample (10 iterations, FAISS's IVF default)."""
        self._index.train(xt)

    def add(self, xb: np.ndarray) -> None:
        """Append each vector, with id i, to the list of its nearest centroid."""
        self._index.add(xb)

    @classmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """Values of nprobe: 1 to nlist in powers of two.

        Raises:
            ValueError: If knob_name is not "nprobe".
        """
        if knob_name != "nprobe" or not isinstance(params, IvfFlatParams):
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
        """Return the ids of the k nearest vectors among the probed cells (see AnnMethod)."""
        _, ids = self._index.search(xq, k)
        return ids

    def faiss_index(self) -> faiss.Index:
        """Return the IVF index; its serialization includes the quantizer's centroids."""
        return self._index
