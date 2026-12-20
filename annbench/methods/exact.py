"""Exact (brute-force) scan baseline: FAISS IndexFlatL2."""

from dataclasses import dataclass

import faiss
import numpy as np

from annbench.methods.base import AnnMethod


@dataclass(frozen=True)
class ExactParams:
    """The exact scan has no build parameters; the empty class keeps D10's rule uniform."""


class ExactScan(AnnMethod):
    """Compares each query with every stored vector; returns the true neighbors.

    Stores the raw float32 vectors (n x d x 4 bytes). In single-query mode FAISS computes the
    distances with its SIMD loop, not BLAS (threshold nq * d >= 128,000).
    """

    name = "exact"
    family = "exact baseline"
    knob_names = ()

    def __init__(self, d: int, params: ExactParams) -> None:
        """Create an empty flat index.

        Args:
            d: Vector dimension.
            params: Build parameters (none for this method).
        """
        self.params = params
        self._index = faiss.IndexFlatL2(d)

    def train(self, xt: np.ndarray) -> None:
        """Do nothing: a flat index needs no training."""

    def add(self, xb: np.ndarray) -> None:
        """Store the database vectors; vector i gets id i."""
        self._index.add(xb)

    @classmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """The exact scan has no knob.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"{cls.name} has no knob {knob_name!r}")

    def set_knob(self, knob_name: str, value: int) -> None:
        """The exact scan has no knob.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"{self.name} has no knob {knob_name!r}")

    def search(self, xq: np.ndarray, k: int) -> np.ndarray:
        """Return the ids of the k nearest stored vectors of each query (see AnnMethod)."""
        _, ids = self._index.search(xq, k)
        return ids

    def faiss_index(self) -> faiss.Index:
        """Return the flat index."""
        return self._index
