"""NumPy k-means used to train product-quantization codebooks. """

import numpy as np


def kmeans(X, n_clusters, *, max_iter=100, tol=1e-4, random_state=0):
    """Return centroids, cluster labels, and the sum of squared distances."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2-D array with at least one feature")
    if not isinstance(n_clusters, (int, np.integer)) or not 1 <= n_clusters <= len(X):
        raise ValueError("n_clusters must be an integer between 1 and len(X)")
    mu = _initialize_centroids(X, n_clusters, random_state)

    for _ in range(max_iter):
        c = assign_clusters(X, mu)
        new_mu = _update_centroids(X, labels=c, K=n_clusters, rng=random_state)
        converged = np.allclose(new_mu, mu, rtol=0, atol=tol)
        mu = new_mu
        if converged:
            break

    c = assign_clusters(X, mu)
    inertia = np.sum((X - mu[c]) ** 2)
    return mu, c, inertia

def assign_clusters(X, centroids):
    """Return one nearest-centroid label per row, using bounded batches."""
    centroids = np.asarray(centroids, dtype=np.float64)
    if centroids.ndim != 2 or not centroids.size:
        raise ValueError("centroids must be a nonempty 2-D array")
    labels = np.empty(len(X), dtype=np.intp)
    batch_size = max(1, (32 * 1024**2) // centroids.nbytes)
    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))
        dist2 = _pairwise_squared_distances(X[start:stop], centroids)
        labels[start:stop] = dist2.argmin(axis=1)
    return labels


def _initialize_centroids(X, K, rng):
    """Choose initial centroids, preferably using k-means++."""
    rng = np.random.default_rng(rng)
    n, d = X.shape

    centroids = np.empty((K, d))
    idx = rng.choice(n)
    centroids[0] = X[idx]
    closest_dist2 = np.full(n, np.inf)

    for k in range(1, K):
        dist2 = _pairwise_squared_distances(X, centroids[k - 1:k])[:, 0]
        np.minimum(closest_dist2, dist2, out=closest_dist2)
        total = closest_dist2.sum()

        if total > 0:
            probabilities = closest_dist2 / total
            idx = rng.choice(n, p=probabilities)
        else:
            idx = rng.choice(n)
        centroids[k] = X[idx]

    return centroids


def _update_centroids(X, labels, K, rng):
    """Compute cluster means and replace empty clusters with sampled rows."""
    rng = np.random.default_rng(rng)
    new_c = np.vstack([
        X[labels == k].mean(axis=0) if np.any(labels == k)
        else X[rng.integers(len(X))]
        for k in range(K)
    ])
    return new_c

def _pairwise_squared_distances(X, centroids):
    differences = X[:, None, :] - centroids[None, :, :]
    return np.einsum("nkd,nkd->nk", differences, differences)
