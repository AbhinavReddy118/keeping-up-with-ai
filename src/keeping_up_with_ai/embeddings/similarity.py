"""
Vector validation, serialization (float32 BLOB), and cosine similarity utilities.
"""

from __future__ import annotations

import numpy as np


def validate_vector(vec: np.ndarray, expected_dim: int | None = None) -> np.ndarray:
    """Validate 1D finite float32 vector with non-zero norm and optional expected dimension."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Vector cannot be empty")
    if expected_dim is not None and arr.size != expected_dim:
        raise ValueError(f"Expected dimension {expected_dim}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains NaN or Inf")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Vector has zero norm")
    return arr


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector."""
    arr = validate_vector(vec)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).astype(np.float32)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] with strict validation."""
    a = validate_vector(vec_a)
    b = validate_vector(vec_b, expected_dim=a.size)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, sim))


def batch_cosine_similarities(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarities between 1D `query` and 2D `matrix` (N x D).
    Returns 1D float32 array of length N.
    """
    q = l2_normalize(query)
    if matrix.size == 0:
        return np.empty(0, dtype=np.float32)
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[1] != q.size:
        raise ValueError(f"Matrix shape {mat.shape} incompatible with query dim {q.size}")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normed = mat / safe_norms
    sims = normed @ q
    return np.clip(sims, -1.0, 1.0).astype(np.float32)


def serialize_vector(vec: np.ndarray) -> bytes:
    """Serialize validated float32 vector to compact binary BLOB (4 bytes per dim)."""
    arr = validate_vector(vec)
    return arr.astype(np.float32).tobytes()


def deserialize_vector(blob: bytes, expected_dim: int) -> np.ndarray:
    """Deserialize compact float32 BLOB and validate dimension & finiteness."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError(f"Expected bytes BLOB, got {type(blob).__name__}")
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    return validate_vector(arr, expected_dim=expected_dim)
