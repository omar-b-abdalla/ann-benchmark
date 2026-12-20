"""Size rules for IVF: the number of cells (nlist) and the training-sample size (D30, D31).

Plain integer arithmetic with no numpy or faiss, so the command line can use it before the
thread variables are set.
"""

import math

# FAISS k-means warns below 39 training points per centroid (ClusteringParameters default).
MIN_POINTS_PER_CENTROID = 39
# Our default training size: 64 points per centroid, inside FAISS's range of 39 to 256 (D31).
TRAIN_POINTS_PER_CENTROID = 64
NLIST_PER_SQRT_N = 4  # nlist is about 4 * sqrt(n) (D30)


def nearest_power_of_two(x: float) -> int:
    """Return the power of two closest to x on a log scale (so 724 -> 512, 725 -> 1024).

    Args:
        x: A positive number.

    Returns:
        2 ** round(log2(x)), at least 1.
    """
    return 2 ** max(0, round(math.log2(x)))


def largest_power_of_two_at_most(x: float) -> int:
    """Return the largest power of two that is <= x, or 1 when x < 2.

    Args:
        x: A positive number.

    Returns:
        The power of two.
    """
    return 2 ** max(0, math.floor(math.log2(x))) if x >= 1 else 1


def default_nlist(n: int) -> int:
    """Number of IVF cells for n vectors: 4 * sqrt(n), rounded to a power of two, capped.

    The cap keeps at least 39 points per cell even when every vector is used for training,
    so k-means never runs below FAISS's minimum. It binds for n < 19,968 and again for
    32,768 <= n < 39,936, where the rule has already jumped to 1024 but n / 39 < 1024.

    Args:
        n: Number of database vectors.

    Returns:
        nlist; 512 at n=20,000, 1024 at 100,000, 4096 at 1,000,000.
    """
    rule = nearest_power_of_two(NLIST_PER_SQRT_N * math.sqrt(n))
    cap = largest_power_of_two_at_most(n / MIN_POINTS_PER_CENTROID)
    return min(rule, cap)


def default_train_size(n: int, nlist: int) -> int:
    """Training-sample size: 64 points per IVF cell, but never more than n.

    Args:
        n: Number of database vectors.
        nlist: Number of IVF cells.

    Returns:
        min(n, 64 * nlist).
    """
    return min(n, TRAIN_POINTS_PER_CENTROID * nlist)


def too_few_points_warning(train_size: int, nlist: int) -> str | None:
    """Return a one-line warning when k-means gets fewer than 39 points per cell, else None.

    Args:
        train_size: Training-sample size.
        nlist: Number of IVF cells.

    Returns:
        The warning text, or None when there are enough points.
    """
    if train_size >= MIN_POINTS_PER_CENTROID * nlist:
        return None
    return (
        f"warning: {train_size:,} training points for nlist={nlist} is "
        f"{train_size / nlist:.1f} per cell, below the {MIN_POINTS_PER_CENTROID} FAISS asks for"
    )
