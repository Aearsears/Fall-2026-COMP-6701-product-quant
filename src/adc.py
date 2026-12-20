"""Asymmetric distance computation (ADC) for a product quantizer."""
import numpy as np


def build_adc_lut(query, centroids, dtype=np.float32):
    """Return (m, kstar) squared distances from each query subvector.

    dtype selects the LUT precision. Use float64 for a reference LUT.
    """
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise ValueError("dtype must be a floating-point type")
    query = np.asarray(query, dtype=dtype)
    centroids = np.asarray(centroids, dtype=dtype)
    _check_centroids(centroids)
    m, _, dsub = centroids.shape
    if query.ndim != 1 or query.size != m * dsub:
        raise ValueError(f"query must have shape ({m * dsub},)")

    sub = query.reshape(m, dsub)
    lut = (centroids * centroids).sum(axis=2)
    lut += (sub * sub).sum(axis=1)[:, None]
    lut -= 2.0 * np.matmul(centroids, sub[:, :, None])[..., 0]
    np.maximum(lut, 0.0, out=lut)
    return lut


def adc_search(codes, lut, k, chunk=None):
    """Return (indices, distances) for the k smallest approximate distances.

    Equal distances are ordered by database index. chunk limits the scan
    buffer to that many database rows. The default scans all rows.
    """
    codes = np.ascontiguousarray(codes)
    lut = np.asarray(lut)
    if lut.ndim != 2:
        raise ValueError("lut must have shape (m, kstar)")
    if not np.issubdtype(lut.dtype, np.floating):
        raise ValueError("lut must be a floating-point array")
    _check_codes(codes, lut.shape[0], lut.shape[1])
    n = codes.shape[0]
    if k < 1 or k > n:
        raise ValueError("k must be in 1..n")
    if chunk is None:
        chunk = n
    if chunk < 1:
        raise ValueError("chunk must be at least 1")

    if chunk >= n:
        distances = _scan(codes, lut, 0, n)
        best = _select(distances, k)
        return best, distances[best]

    candidates = []
    candidate_distances = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        distances = _scan(codes, lut, start, stop)
        local = _select(distances, min(k, stop - start))
        candidates.append(local + start)
        candidate_distances.append(distances[local])
    candidates = np.concatenate(candidates)
    candidate_distances = np.concatenate(candidate_distances)
    best = _select(candidate_distances, k, candidates)
    return candidates[best], candidate_distances[best]


def adc_search_batch(codes, centroids, queries, k, chunk=None):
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
        indices[i], distances[i] = adc_search(codes, lut, k, chunk)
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


def _scan(codes, lut, start, stop):
    """Return summed ADC distances for codes[start:stop]."""
    block = codes[start:stop]
    distances = np.zeros(len(block), dtype=lut.dtype)
    for j in range(lut.shape[0]):
        distances += lut[j][block[:, j]]
    return distances


def _select(distances, k, indices=None):
    """Return k positions of the smallest distances, with ties by index."""
    # Partition only to find the cutoff. Arbitrary ties can straddle it.
    cutoff = np.partition(distances, k - 1)[k - 1]
    if np.isnan(cutoff):
        closer = np.flatnonzero(~np.isnan(distances))
        tied = np.flatnonzero(np.isnan(distances))
    else:
        closer = np.flatnonzero(distances < cutoff)
        tied = np.flatnonzero(distances == cutoff)
    remaining = k - len(closer)
    # Local positions are already in index order. Merged chunks may not be.
    if indices is not None and len(tied) > remaining:
        tied = tied[np.argpartition(indices[tied], remaining - 1)[:remaining]]
    candidates = np.concatenate((closer, tied[:remaining]))
    ids = candidates if indices is None else indices[candidates]
    order = np.lexsort((ids, distances[candidates]))
    return candidates[order]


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
