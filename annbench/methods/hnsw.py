"""HNSW graph index: FAISS IndexHNSWFlat over full float32 vectors.

There is no training: add() inserts the vectors one by one into a layered graph, linking
each to its nearest already-inserted neighbours. search() starts at the top layer, walks
greedily down, and on layer 0 keeps a list of the efSearch best candidates while exploring.
"""

from dataclasses import dataclass

import faiss
import numpy as np

from annbench.methods.base import AnnMethod

EF_SEARCH_VALUES: tuple[int, ...] = (10, 16, 32, 64, 128, 256, 512, 1024, 2048)


@dataclass(frozen=True)
class HnswParams:
    """Build parameters of the HNSW index.

    Attributes:
        m: Links per node on the upper layers; layer 0 gets 2 * m (D37).
        ef_construction: Candidate-list size while inserting (D-e, A42).
        seed: Seed of the random layer each vector is assigned to (D40).
    """

    m: int = 32
    ef_construction: int = 200
    seed: int = 0


class Hnsw(AnnMethod):
    """HNSW; the knob efSearch is the size of the candidate list kept during search."""

    name = "hnsw"
    family = "graph"
    knob_names = ("efSearch",)

    def __init__(self, d: int, params: HnswParams) -> None:
        """Create an empty graph index.

        Args:
            d: Vector dimension.
            params: Build parameters.
        """
        self.params = params
        self._index = faiss.IndexHNSWFlat(d, params.m)
        self._index.hnsw.efConstruction = params.ef_construction
        # FAISS draws each vector's layer with a generator seeded 12345; use our seed.
        self._index.hnsw.rng = faiss.RandomGenerator(params.seed)

    def train(self, xt: np.ndarray) -> None:
        """Do nothing: the graph is built while adding, from the data itself."""

    def add(self, xb: np.ndarray) -> None:
        """Insert every vector into the graph; vector i gets id i."""
        self._index.add(xb)

    @classmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """Values of efSearch from 10 to 2048 (2048 shows the curve level off, D60).

        Raises:
            ValueError: If knob_name is not "efSearch".
        """
        if knob_name != "efSearch":
            raise ValueError(f"{cls.name} has no knob {knob_name!r}")
        return list(EF_SEARCH_VALUES)

    def set_knob(self, knob_name: str, value: int) -> None:
        """Set efSearch for the next search; FAISS uses max(efSearch, k).

        Raises:
            ValueError: If knob_name is not "efSearch" or value < 1.
        """
        if knob_name != "efSearch" or value < 1:
            raise ValueError(f"{self.name}: bad knob {knob_name}={value}")
        self._index.hnsw.efSearch = value

    def search(self, xq: np.ndarray, k: int) -> np.ndarray:
        """One C++ call: greedy descent through the layers, then a beam search on layer 0."""
        _, ids = self._index.search(xq, k)
        return ids

    def faiss_index(self) -> faiss.Index:
        """Return the HNSW index: graph links plus the full vectors."""
        return self._index
