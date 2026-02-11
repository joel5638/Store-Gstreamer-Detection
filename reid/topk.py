"""Retrieve top-K gallery indices per query from similarity matrix."""

import numpy as np


def retrieve_top_k(similarity: np.ndarray, k: int, min_similarity: float = 0.0) -> list[list[tuple[int, float]]]:
    """
    similarity (Q, G). For each query row, return list of (gallery_idx, score) for top-k.
    Only include scores >= min_similarity.
    """
    result = []
    for row in similarity:
        order = np.argsort(-row)
        top = [(int(idx), float(row[idx])) for idx in order[:k] if row[idx] >= min_similarity]
        result.append(top)
    return result
