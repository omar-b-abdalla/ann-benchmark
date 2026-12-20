"""LSH with random hyperplanes: FAISS IndexLSH after a centring step (D9, D29, D32).

Each vector becomes nbits bits. Bit j is 1 when the centred vector lies on the positive side
of hyperplane j. A query is answered by comparing its code with all n stored codes and
returning the k codes that differ in the fewest bits (Hamming distance). There is no
re-ranking with real distances.
"""

from dataclasses import dataclass

import faiss
import numpy as np

from annbench.methods.base import AnnMethod

# Code lengths swept, low recall to high. At 4096 bits a code takes 512 bytes, the same as
# the float32 vector itself (128 x 4 bytes).
LSH_NBITS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096)

# Rows encoded per FAISS add call (D68). FAISS projects all rows of one call into a single
# float buffer of rows x nbits; at 1M rows and 4096 bits that is 16.4 GB and swaps on a
# 16 GiB Mac. 100,000 rows cap it at 1.64 GB. The codes do not depend on the chunking.
ADD_CHUNK_ROWS = 100_000


@dataclass(frozen=True)
class LshParams:
    """Build parameters of the LSH index.

    Attributes:
        nbits: Code length in bits; the knob, so each value gets its own index (D7).
        seed: Seed of the random projection, from the methods stream (D32).
        centre: Subtract the training-sample mean before hashing (D29). False gives FAISS's
            default behaviour, hyperplanes through the origin.
    """

    nbits: int = 256
    seed: int = 0
    centre: bool = True


class Lsh(AnnMethod):
    """Random-hyperplane LSH (Charikar 2002), searched by a Hamming scan over all codes."""

    name = "lsh"
    family = "hashing"
    knob_names = ("nbits",)
    knob_needs_rebuild = True

    def __init__(self, d: int, params: LshParams) -> None:
        """Create an untrained index: projection drawn now, mean learned in train().

        Args:
            d: Vector dimension.
            params: Build parameters.
        """
        self.params = params
        # rotate_data=True: multiply by a random (nbits x d) matrix whose rows are the
        # hyperplane normals. train_thresholds=False: a bit is 1 when the value is >= 0.
        self._lsh = faiss.IndexLSH(d, params.nbits, True, False)
        # FAISS always draws the matrix with seed 5; redraw it from our seed.
        self._lsh.rrot.init(params.seed)
        self._index: faiss.Index = self._lsh
        if params.centre:
            # The transform runs before the LSH index in train, add and search, so base
            # vectors and queries are centred with the same mean.
            self._centering = faiss.CenteringTransform(d)
            self._index = faiss.IndexPreTransform(self._centering, self._lsh)

    def train(self, xt: np.ndarray) -> None:
        """Learn the mean of the training sample (the projection needs no training)."""
        self._index.train(xt)

    def add(self, xb: np.ndarray, chunk_rows: int = ADD_CHUNK_ROWS) -> None:
        """Encode the database vectors into codes; vector i gets id i.

        Args:
            xb: Base vectors.
            chunk_rows: Rows per FAISS add call. Each code depends only on its own vector,
                so the codes are the same for any chunk size; only peak memory changes.
        """
        for start in range(0, xb.shape[0], chunk_rows):
            # Ids keep counting across calls: FAISS numbers vectors in the order added.
            self._index.add(xb[start : start + chunk_rows])

    @classmethod
    def knob_values(cls, knob_name: str, params: object) -> list[int]:
        """Code lengths to sweep, each a separate build.

        Raises:
            ValueError: If knob_name is not "nbits".
        """
        if knob_name != "nbits":
            raise ValueError(f"{cls.name} has no knob {knob_name!r}")
        return list(LSH_NBITS)

    def set_knob(self, knob_name: str, value: int) -> None:
        """LSH has no search-time knob: nbits is fixed at construction.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"{self.name} has no search-time knob; {knob_name!r} needs a rebuild")

    def search(self, xq: np.ndarray, k: int) -> np.ndarray:
        """Return the ids of the k codes nearest in Hamming distance (see AnnMethod)."""
        _, ids = self._index.search(xq, k)
        return ids

    def faiss_index(self) -> faiss.Index:
        """Return the whole index: centring transform (if any), projection and codes."""
        return self._index


class LshUncentred(Lsh):
    """The same LSH without centring: hyperplanes through the origin, FAISS's default (D33).

    A separate method name, so its rows form their own curve next to centred LSH (D59). The
    registry gives it the same projection seed as centred LSH, so the two differ only in
    the centring.
    """

    name = "lsh_uncentred"

    def __init__(self, d: int, params: LshParams) -> None:
        """Create an untrained uncentred index.

        Raises:
            ValueError: If params.centre is True (that is the "lsh" method).
        """
        if params.centre:
            raise ValueError("lsh_uncentred needs LshParams(centre=False)")
        super().__init__(d, params)
