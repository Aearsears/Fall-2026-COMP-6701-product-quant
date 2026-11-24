"""NumPy implementation of k-means++ initialization and Lloyd's algorithm.

Distances are squared L2. Assignment is blocked over samples to bound working
memory. Empty clusters keep their old center.
"""

import numpy as np


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _matrix(values, name="X", allow_empty=False, *, dtype=np.float32):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] == 0 or (not allow_empty and len(array) == 0):
        raise ValueError(f"{name} must be a 2-D array with positive feature dimension" +
                         ("" if allow_empty else " and at least one row"))
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(array, dtype=dtype)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} values must be representable as {np.dtype(dtype).name}")
    return array


def _seed(value):
    if value is not None and (isinstance(value, (bool, np.bool_)) or
                             not isinstance(value, (int, np.integer)) or value < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    return None if value is None else int(value)


def _squared_to_center(x, center, batch_size):
    distances = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        diff = x[start:stop].astype(np.float64) - center
        distances[start:stop] = np.einsum("ij,ij->i", diff, diff)
    return distances


def _initialize_plus_plus(x, k, rng, batch_size):
    selected = np.zeros(len(x), dtype=bool)
    centers = np.empty((k, x.shape[1]), dtype=x.dtype)
    index = int(rng.integers(len(x)))
    closest = None
    for j in range(k):
        centers[j] = x[index]
        selected[index] = True
        if j == k - 1:
            break
        distance = _squared_to_center(x, centers[j], batch_size)
        closest = distance if closest is None else np.minimum(closest, distance)
        closest[selected] = 0.0
        total = closest.sum()
        if total > 0:
            index = int(rng.choice(len(x), p=closest / total))
        else:
            # All remaining samples coincide with an existing center. Select a
            # new row anyway; duplicate center values are valid in this case.
            index = int(rng.choice(np.flatnonzero(~selected)))
    return centers


def k_means_plus_plus_init(X, K, seed=0):
    """Select K initial centers; probability is proportional to squared distance."""
    x = _matrix(X)
    k = _positive_integer(K, "K")
    if k > len(x):
        raise ValueError("K cannot exceed the number of training rows")
    return _initialize_plus_plus(x, k, np.random.default_rng(_seed(seed)), 1024)


def _nearest_centroids(x, centers, batch_size):
    """Assign validated arrays; ties select the lowest centroid index.

    Direct float64 differences avoid cancellation when comparing nearby centers.
    Limit the number of rows to keep the difference buffer around 32 MiB or less
    when one row fits within that budget.
    """
    labels = np.empty(len(x), dtype=np.int64)
    costs = np.empty(len(x), dtype=np.float64)
    centers = centers.astype(np.float64, copy=False)
    max_rows = max(1, (32 * 1024**2) // centers.nbytes)
    batch_size = min(batch_size, max_rows)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        differences = x[start:stop, None, :] - centers[None, :, :]
        distances = np.einsum("nkd,nkd->nk", differences, differences)
        del differences
        chosen = np.argmin(distances, axis=1)
        labels[start:stop] = chosen
        costs[start:stop] = distances[np.arange(stop - start), chosen]
    return labels, costs


class KMeans:
    """Lloyd k-means with deterministic seeded initialization.

    max_iter counts center-update steps. tol is the absolute maximum L2
    displacement of any center. inertia_history_ includes initial SSE and SSE
    after each update/reassignment. A fit always restarts from the given seed.
    """

    def __init__(self, n_clusters, *, max_iter=100, tol=1e-4, seed=0,
                 batch_size=1024, init="k-means++"):
        self.n_clusters = _positive_integer(n_clusters, "n_clusters")
        self.max_iter = _positive_integer(max_iter, "max_iter")
        self.batch_size = _positive_integer(batch_size, "batch_size")
        if not np.isscalar(tol) or not np.isreal(tol) or not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        if init not in ("k-means++", "random"):
            raise ValueError("init must be 'k-means++' or 'random'")
        self.tol, self.seed, self.init = float(tol), _seed(seed), init
        self.centroids = None

    def fit(self, X):
        """Train on X with shape (N, D), returning self without modifying X."""
        return self._fit(_matrix(X), np.random.default_rng(self.seed))

    def _fit(self, x, rng):
        if self.n_clusters > len(x):
            raise ValueError("n_clusters cannot exceed the number of training rows")
        if self.init == "k-means++":
            centers = _initialize_plus_plus(x, self.n_clusters, rng, self.batch_size)
        else:
            centers = x[rng.choice(len(x), self.n_clusters, replace=False)].copy()
        labels, costs = _nearest_centroids(x, centers, self.batch_size)
        history = [float(costs.sum())]
        for iteration in range(1, self.max_iter + 1):
            sums = np.zeros_like(centers, dtype=np.float64)
            np.add.at(sums, labels, x)
            counts = np.bincount(labels, minlength=self.n_clusters)
            occupied = counts > 0
            updated = centers.copy()
            updated[occupied] = sums[occupied] / counts[occupied, None]
            shift = float(np.max(np.linalg.norm(
                updated.astype(np.float64) - centers, axis=1)))
            centers = updated
            labels, costs = _nearest_centroids(x, centers, self.batch_size)
            history.append(float(costs.sum()))
            if shift <= self.tol:
                break
        self.centroids = centers
        self.labels_ = labels
        self.inertia_ = history[-1]
        self.inertia_history_ = history
        self.n_iter_ = iteration
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        """Return nearest-center IDs for each row, including an empty batch."""
        if self.centroids is None:
            raise RuntimeError("Call fit before predict")
        x = _matrix(X, allow_empty=True)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("X feature dimension does not match training data")
        return _nearest_centroids(x, self.centroids, self.batch_size)[0]


def fit_kmeans(X, K, seed=0, **kwargs):
    """Functional interface returning only the (K, D) float32 centroids."""
    return KMeans(K, seed=seed, **kwargs).fit(X).centroids


def kmeans(X, n_clusters, *, max_iter=100, tol=1e-4, random_state=0):
    """Return float64 centroids, nearest-center labels, and total squared error."""
    model = KMeans(n_clusters, max_iter=max_iter, tol=tol)
    model._fit(_matrix(X, dtype=np.float64), np.random.default_rng(random_state))
    return model.centroids, model.labels_, model.inertia_


def assign_clusters(X, centroids, *, batch_size=1024):
    """Return one nearest-center label per row, including for empty batches."""
    x = _matrix(X, allow_empty=True, dtype=np.float64)
    centers = _matrix(centroids, "centroids", dtype=np.float64)
    if x.shape[1] != centers.shape[1]:
        raise ValueError("X and centroids must have the same feature dimension")
    batch_size = _positive_integer(batch_size, "batch_size")
    return _nearest_centroids(x, centers, batch_size)[0]
