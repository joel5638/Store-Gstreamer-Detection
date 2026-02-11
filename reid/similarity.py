"""Similarity between query and gallery features (cosine)."""

import numpy as np


def cosine_similarity_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """query (Q, D), gallery (G, D) -> (Q, G) similarity in [0, 1]."""
    if query.size == 0 or gallery.size == 0:
        return np.empty((len(query), len(gallery)))
    q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
    g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-8)
    return (q @ g.T).astype(np.float32)
