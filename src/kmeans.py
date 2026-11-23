"""NumPy k-means used to train product-quantization codebooks. """

import numpy as np


def kmeans(X, n_clusters, *, max_iter=100, tol=1e-4, random_state=0):
    """Return centroids, cluster labels, and the sum of squared distances."""
    mu = _initialize_centroids(X, n_clusters, random_state)
    c = assign_clusters(X, mu)

    for it in range(max_iter):
        c = assign_clusters(X, mu)

        new_mu = _update_centroids(X, labels=c, K=n_clusters, rng=random_state)

        if np.allclose(new_mu, mu, atol=tol):
            break

        mu = new_mu

    c = assign_clusters(X, mu)
    inertia = np.sum((X - mu[c]) ** 2)
    return mu, c, inertia

def assign_clusters(X, centroids):
    """Return nearest-centroid labels and squared distances.

    X has shape (n_samples, n_features), and centroids has shape
    (n_clusters, n_features). Both returned arrays have shape (n_samples,).
    Process rows in batches to limit distance-matrix memory usage. 
    """
    dist2 = _pairwise_squared_distances(X, centroids)
    c = dist2.argmin(axis=1)
    return c 



def _initialize_centroids(X, K, rng):
    """Choose initial centroids, preferably using k-means++."""
    rng = np.random.default_rng(rng)
    n, d = X.shape

    centroids = np.zeros((K, d)) 
    idx = rng.choice(n)
    centroids[0] = X[idx]

    for k in range(1, K):
        
        dist2 = _pairwise_squared_distances(X, centroids[:k])
        closest_dist2 = np.min(dist2, axis=1)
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
    # Broadcast to (n, K, d), then sum squared differences over features.
    X_b = X[:, None, :]; c_b = centroids[None, :, :]
    differences = X_b - c_b 
    return np.sum(differences ** 2, axis=2)
