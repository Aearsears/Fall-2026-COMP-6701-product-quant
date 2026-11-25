"""Train product-quantization codebooks and encode database vectors.

Reconstruction is provided by src.adc.reconstruct.
"""

import numpy as np

from src.kmeans import assign_clusters, kmeans


def train_pq(X_train, m, kstar=256, *, random_state=0):
    """Return float32 codebooks with shape (m, kstar, D // m).

    X_train has shape (n_samples, D), where D must be divisible by m.
    Train one independent k-means model per contiguous feature subspace.
    Supports up to 256 centers per subspace for byte-sized codes.
    """
    X_train = np.asarray(X_train, dtype=np.float32)
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("m must be a positive integer")
    if X_train.ndim != 2 or X_train.shape[1] == 0 or X_train.shape[1] % m:
        raise ValueError("X_train must be a 2-D array with D divisible by m")
    if not isinstance(kstar, (int, np.integer)) or not 1 <= kstar <= min(256, len(X_train)):
        raise ValueError("kstar must be between 1 and min(256, len(X_train))")

    rng = np.random.default_rng(random_state)
    return np.asarray([
        kmeans(part, kstar, random_state=rng)[0]
        for part in np.split(X_train, m, axis=1)
    ], dtype=np.float32)


def encode_pq(X, centroids):
    """Return integer PQ codes with shape (n_samples, m).

    X has shape (n_samples, D). Centroids has shape (m, kstar, D // m),
    matching the codebook format expected by src.adc.
    Use uint8 codes when kstar <= 256.
    """
    X = np.asarray(X, dtype=np.float32)
    centroids = np.asarray(centroids, dtype=np.float32)
    if centroids.ndim != 3 or min(centroids.shape) == 0:
        raise ValueError("centroids must have shape (m, kstar, dsub) with positive dimensions")
    m, kstar, dsub = centroids.shape
    if X.ndim != 2 or X.shape[1] != m * dsub:
        raise ValueError("X must have shape (n_samples, m * dsub)")
    if not np.isfinite(X).all() or not np.isfinite(centroids).all():
        raise ValueError("X and centroids must be finite")

    codes = np.empty((len(X), m), dtype=np.min_scalar_type(kstar - 1))
    for j, part in enumerate(np.split(X, m, axis=1)):
        codes[:, j] = assign_clusters(part, centroids[j])
    return codes
