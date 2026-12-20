"""The interface every index in the benchmark implements.

The harness (runner, timing, recall, CSV, plots) only talks to AnnMethod, so every method goes
through the same train -> add -> set_knob -> search path and is measured the same way.
"""

from abc import ABC, abstractmethod
from typing import ClassVar

import faiss
import numpy as np


class AnnMethod(ABC):
    """One nearest-neighbor index under study.

    Class attributes describe the method for the CSV and the CLI:

    Attributes:
        name: Short identifier used by --methods and in the CSV, e.g. "ivf_flat".
        family: Method family from the brief, e.g. "partitioning" or "graph".
        knob_names: Names of the knobs this method can sweep. The first one is the main knob
            that draws the method's curve; any others get their own smaller sweep. Empty for
            the exact scan.
        knob_needs_rebuild: True when the method's knobs change the index itself (LSH code
            length). Such a knob is a field of the method's parameters dataclass with the same
            name; the runner builds a fresh object for every value, passing the value to the
            constructor. False when the knobs are read only at search time (set_knob).
    """

    name: ClassVar[str]
    family: ClassVar[str]
    knob_names: ClassVar[tuple[str, ...]] = ()
    knob_needs_rebuild: ClassVar[bool] = False

    @abstractmethod
    def train(self, xt: np.ndarray) -> None:
        """Learn whatever the index needs before vectors can be added.

        Centroids for IVF, codebooks for PQ, hyperplanes for LSH; a no-op for the exact scan
        and HNSW. Kept separate from add() because the brief reports the two times apart.

        Args:
            xt: Training sample, shape (train_size, d), C-contiguous float32. The same sample is
                given to every method.
        """

    @abstractmethod
    def add(self, xb: np.ndarray) -> None:
        """Insert the database vectors into the trained index.

        Args:
            xb: Database vectors, shape (n, d), C-contiguous float32. Vector i gets id i.
        """

    @classmethod
    @abstractmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """Return the values to sweep for one knob, ordered from low recall to near-exact.

        A classmethod so the runner can ask before any index exists, which it must do for a
        rebuild knob: each value is needed to construct its own object. The build parameters
        are passed because a range can depend on them (IVF probes 1 to nlist cells).

        Args:
            knob_name: One of the names in knob_names.
            params: The method's parameters dataclass.

        Returns:
            The knob values, in increasing order of expected recall.
        """

    @abstractmethod
    def set_knob(self, knob_name: str, value: int) -> None:
        """Change one search-time knob; takes effect at the next search().

        Never changes how the index is built: rebuild knobs are constructor parameters.

        Args:
            knob_name: One of the names in knob_names.
            value: The new value. Other knobs keep their current values.

        Raises:
            ValueError: If knob_name is not a search-time knob of this method.
        """

    @abstractmethod
    def search(self, xq: np.ndarray, k: int) -> np.ndarray:
        """Return the ids of the k approximate nearest neighbors of each query.

        When an index finds fewer than k candidates for a query (for example IVF probing
        cells that hold fewer than k vectors), FAISS fills the remaining slots with -1.
        Recall must count a -1 as a miss, never as a match.

        Args:
            xq: Query vectors, shape (n_queries, d), C-contiguous float32.
            k: Number of neighbors per query.

        Returns:
            Ids of shape (n_queries, k), dtype int64, nearest first, -1 for missing results.
        """

    @abstractmethod
    def faiss_index(self) -> faiss.Index:
        """Return the FAISS index object that holds this method's whole structure.

        Returns:
            The index whose serialized size is the method's memory footprint.
        """

    @classmethod
    def fixed_knobs(cls, knob_name: str, params: object) -> dict[str, int]:
        """Values the other search-time knobs keep while one knob is swept.

        Only a method with two knobs needs this (IVF+PQ+rerank sweeps nprobe at a fixed
        re-rank factor, then the factor at a fixed nprobe). The runner sets these before the
        sweep and writes them to the CSV column fixed_knobs.

        Args:
            knob_name: The knob being swept.
            params: The method's parameters dataclass.

        Returns:
            Knob name -> value; empty by default.
        """
        return {}

    def serialized_bytes(self) -> int:
        """Return the number of bytes of the index's FAISS serialization.

        Returns:
            Size of the serialized index in bytes.
        """
        return int(faiss.serialize_index(self.faiss_index()).nbytes)

    def rebuilt_at_load_bytes(self) -> int:
        """Bytes of structures FAISS does not store but rebuilds in RAM when the index loads.

        Zero for every index except IVF+PQ, whose precomputed distance table is rebuilt
        (D39). Checked against index_read.cpp of FAISS 1.16.0.

        Returns:
            Extra in-RAM bytes not counted by serialized_bytes().
        """
        return 0

    def memory_bytes(self) -> int:
        """Return the in-RAM index size: serialized size plus structures rebuilt at load (D39).

        Every method is measured by the same two functions, so the numbers are comparable by
        construction. The serialized form contains the stored vectors or codes, centroids,
        codebooks and graph links, but not the Python interpreter or temporary buffers.

        Returns:
            Index size in bytes.
        """
        return self.serialized_bytes() + self.rebuilt_at_load_bytes()
