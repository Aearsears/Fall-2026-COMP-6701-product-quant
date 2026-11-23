"""Train product-quantization codebooks and encode database vectors.

Reconstruction is provided by src.adc.reconstruct.
"""

import numpy as np

from src.kmeans import assign_clusters, kmeans


def train_pq(X_train, m, kstar=256, *, random_state=0):
    """Return float32 codebooks with shape (m, kstar, D // m).

    X_train has shape (n_samples, D), where D must be divisible by m.
    Train one independent k-means model per contiguous feature subspace.
    """
    # Validate dimensions and split the features into m equal subspaces.
    # Run kmeans on each subspace and collect its centroids.
    raise NotImplementedError


def encode_pq(X, centroids):
    """Return integer PQ codes with shape (n_samples, m).

    X has shape (n_samples, D). Centroids has shape (m, kstar, D // m),
    matching the codebook format expected by src.adc.
    Use uint8 codes when kstar <= 256.
    """
    # Assign each subvector to its nearest centroid in its own subspace.
    raise NotImplementedError
