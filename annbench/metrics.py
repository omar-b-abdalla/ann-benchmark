"""Accuracy metrics: recall@k of returned ids against ground-truth ids."""

import numpy as np


def recall_at_k(found_ids: np.ndarray, true_ids: np.ndarray) -> float:
    """Mean over queries of |returned ∩ true| / k (brief, Section 2).

    For every true neighbor we ask whether it appears anywhere in the returned row. Counting
    from the true side means each true id counts at most once, so a row that repeats an id
    cannot score above its real matches. A returned -1 (FAISS: no result) never equals a
    true id, because true ids are non-negative, so it is a miss (D4).

    Args:
        found_ids: (n_queries, k) ids returned by an index, -1 for missing results.
        true_ids: (n_queries, k) exact neighbor ids, all >= 0.

    Returns:
        Recall in [0, 1].
    """
    if found_ids.shape != true_ids.shape or true_ids.ndim != 2:
        raise ValueError(f"shapes differ: found {found_ids.shape}, true {true_ids.shape}")
    if np.any(true_ids < 0):
        raise ValueError("true ids must be non-negative")
    k = true_ids.shape[1]
    # matches[q, i, j] is True when returned id i of query q equals true id j.
    matches = found_ids[:, :, np.newaxis] == true_ids[:, np.newaxis, :]
    true_id_found = matches.any(axis=1)  # (n_queries, k): was true id j returned at all?
    return float(true_id_found.sum(axis=1).mean() / k)
