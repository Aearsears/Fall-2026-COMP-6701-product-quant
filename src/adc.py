"""Asymmetric distance computation (ADC) for a product quantizer."""
import numpy as np


def build_adc_lut(query, centroids):
    """Return (m, kstar) squared distances from each query subvector."""
    query = np.asarray(query, dtype=np.float32)
    centroids = np.asarray(centroids, dtype=np.float32)
    _check_centroids(centroids)
    m, _, dsub = centroids.shape
    if query.ndim != 1 or query.size != m * dsub:
        raise ValueError(f"query must have shape ({m * dsub},)")

    sub = query.reshape(m, dsub)
    lut = (centroids * centroids).sum(axis=2)
    lut += (sub * sub).sum(axis=1)[:, None]
    lut -= 2.0 * np.einsum("md,mkd->mk", sub, centroids)
    np.maximum(lut, 0.0, out=lut)
    return lut


def adc_search(codes, lut, k):
    """Return (indices, distances) for the k smallest approximate distances."""
    codes = np.asarray(codes)
    lut = np.asarray(lut, dtype=np.float32)
    if lut.ndim != 2:
        raise ValueError("lut must have shape (m, kstar)")
    _check_codes(codes, lut.shape[0], lut.shape[1])
    n = codes.shape[0]
    if k < 1 or k > n:
        raise ValueError("k must be in 1..n")

    distances = lut[np.arange(lut.shape[0]), codes].sum(axis=1)
    best = np.argpartition(distances, k - 1)[:k]
    best = best[np.argsort(distances[best], kind="stable")]
    return best, distances[best]


def adc_search_batch(codes, centroids, queries, k):
    """Search every query. Return (q, k) indices and distances."""
    codes = np.asarray(codes)
    centroids = np.asarray(centroids, dtype=np.float32)
    queries = np.asarray(queries, dtype=np.float32)
    _check_centroids(centroids)
    m, kstar, dsub = centroids.shape
    _check_codes(codes, m, kstar)
    if queries.ndim != 2 or queries.shape[1] != m * dsub:
        raise ValueError(f"queries must have shape (q, {m * dsub})")
    if k < 1 or k > len(codes):
        raise ValueError("k must be in 1..n")

    indices = np.empty((len(queries), k), dtype=np.int64)
    distances = np.empty((len(queries), k), dtype=np.float32)
    for i, query in enumerate(queries):
        lut = build_adc_lut(query, centroids)
        indices[i], distances[i] = adc_search(codes, lut, k)
    return indices, distances


def reconstruct(codes, centroids):
    """Return the decoded database vectors with shape (n, D)."""
    codes = np.asarray(codes)
    centroids = np.asarray(centroids, dtype=np.float32)
    _check_centroids(centroids)
    m, kstar, dsub = centroids.shape
    _check_codes(codes, m, kstar)
    decoded = centroids[np.arange(m), codes]
    return decoded.reshape(len(codes), m * dsub)


def _check_centroids(centroids):
    if centroids.ndim != 3:
        raise ValueError("centroids must have shape (m, kstar, dsub)")
    if min(centroids.shape) < 1:
        raise ValueError("centroid dimensions must be positive")


def _check_codes(codes, m, kstar):
    if codes.ndim != 2 or codes.shape[1] != m:
        raise ValueError("codes must have shape (n, m)")
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("codes must be an integer array")
    if codes.size and (codes.min() < 0 or codes.max() >= kstar):
        raise ValueError("code values must be in 0..kstar-1")
