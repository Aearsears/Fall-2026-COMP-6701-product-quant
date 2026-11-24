"""Product quantization training and encoding, compatible with src.adc.

The database is split into contiguous, equal-width subspaces. Each subspace
has its own learned k-means codebook. Codes use one byte per subspace (no bit
packing); k is restricted to 256 to match the current benchmark's accounting.
"""

import numpy as np

from src.adc import reconstruct as reconstruct_vectors
from src.kmeans import KMeans, _matrix, _nearest_centroids, _positive_integer


class ProductQuantizer:
    """Learn (m, k, D/m) float32 centers; encode (N, D) as (N, m) uint8.

    fit uses training vectors only. encode does not retrain or append to an
    index. The object retains codebooks and small diagnostics, not training
    vectors, database vectors, per-sample labels, or database codes.
    """

    def __init__(self, m=8, k=256, seed=0, *, max_iter=100, tol=1e-4,
                 batch_size=1024, init="k-means++"):
        self.m = _positive_integer(m, "m")
        self.k = _positive_integer(k, "k")
        if self.k > 256:
            raise ValueError("k must be <= 256 for this uint8 PQ implementation")
        # Share the same validation and options with standalone k-means.
        options = KMeans(k, seed=seed, max_iter=max_iter, tol=tol,
                         batch_size=batch_size, init=init)
        self.seed, self.max_iter, self.tol = options.seed, options.max_iter, options.tol
        self.batch_size, self.init = options.batch_size, options.init
        self.centroids = None

    @property
    def codebooks(self):
        """Alias for centroids; this does not allocate a second codebook."""
        return self.centroids

    def fit(self, X_train):
        """Train independent codebooks; return self. D must be divisible by m."""
        x = _matrix(X_train, "X_train")
        n, dim = x.shape
        if dim % self.m:
            raise ValueError("Training dimension must be divisible by m")
        if n < self.k:
            raise ValueError("Need at least k training vectors")
        dsub = dim // self.m
        centroids = np.empty((self.m, self.k, dsub), dtype=np.float32)
        histories, iterations, inertias = [], [], []
        # Independent random streams per subspace, reproduced by the root seed.
        children = np.random.SeedSequence(self.seed).spawn(self.m)
        subspace_seeds = [int(child.generate_state(1)[0]) for child in children]
        for j, seed in enumerate(subspace_seeds):
            part = x[:, j * dsub:(j + 1) * dsub]
            model = KMeans(self.k, seed=seed, max_iter=self.max_iter, tol=self.tol,
                           batch_size=self.batch_size, init=self.init).fit(part)
            centroids[j] = model.centroids
            histories.append(model.inertia_history_)
            iterations.append(model.n_iter_)
            inertias.append(model.inertia_)
        self.centroids, self.dimension_, self.dsub_ = centroids, dim, dsub
        self.subspace_seeds_ = subspace_seeds
        self.inertia_history_, self.n_iter_ = histories, iterations
        self.inertia_ = float(sum(inertias))
        return self

    def _require_fit(self):
        if self.centroids is None:
            raise RuntimeError("Call fit before encoding or reconstructing")

    def encode(self, X):
        """Assign every subvector to its nearest center without changing X."""
        self._require_fit()
        x = _matrix(X, allow_empty=True)
        if x.shape[1] != self.dimension_:
            raise ValueError("X feature dimension does not match training data")
        return _encode_subspaces(x, self.centroids, self.batch_size)

    def reconstruct(self, codes):
        """Decode codes using the same implementation as the existing ADC tests."""
        self._require_fit()
        return reconstruct_vectors(codes, self.centroids)


def _encode_subspaces(x, centroids, batch_size):
    m, kstar, dsub = centroids.shape
    codes = np.empty((len(x), m), dtype=np.min_scalar_type(kstar - 1))
    for j, codebook in enumerate(centroids):
        part = x[:, j * dsub:(j + 1) * dsub]
        codes[:, j] = _nearest_centroids(part, codebook, batch_size)[0]
    return codes


def train_pq(X_train, m, kstar=256, *, random_state=0):
    """Train and return float32 codebooks with up to 256 centers per subspace."""
    return ProductQuantizer(m=m, k=kstar, seed=random_state).fit(X_train).centroids


def encode_pq(X, centroids):
    """Return nearest-centroid codes for codebooks of shape (m, kstar, dsub)."""
    codebooks = np.asarray(centroids)
    if codebooks.ndim != 3 or min(codebooks.shape) < 1:
        raise ValueError("centroids must have shape (m, kstar, dsub) with positive dimensions")
    m, kstar, dsub = codebooks.shape
    codebooks = _matrix(codebooks.reshape(m * kstar, dsub), "centroids").reshape(
        m, kstar, dsub)
    x = _matrix(X, allow_empty=True)
    if x.shape[1] != m * dsub:
        raise ValueError("X feature dimension does not match codebooks")
    return _encode_subspaces(x, codebooks, 1024)
