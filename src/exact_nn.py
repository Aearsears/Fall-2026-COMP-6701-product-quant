import numpy as np


def exact_knn_search(X_db, X_query, k):
    """
    Perform an exact k-nearest neighbors search using brute-force.

    Args:
        X_db (np.ndarray): Database vectors of shape (N, D).
        X_query (np.ndarray): Query vectors of shape (M, D).
        k (int): Number of nearest neighbors to retrieve.

    Returns:
        np.ndarray: Database row indices of shape (M, k), one row per query,
        sorted by increasing squared Euclidean distance. Distances are not returned.
    """ 
    
    # Compute the squared Euclidean distances between all database and query vectors
    diff = X_db[None, :, :] - X_query[:, None, :] #Shape: (M, N, D)
    dists = np.sum(diff ** 2, axis=2) # Shape: (M, N)

    # Get the indices of the k smallest distances for each query
    knn_indices = np.argpartition(dists, k, axis=1)[:, :k]

    # Sort the indices based on the actual distances
    knn_indices_sorted = np.argsort(dists[np.arange(dists.shape[0])[:, None], knn_indices], axis=1)
    knn_indices = knn_indices[np.arange(knn_indices.shape[0])[:, None], knn_indices_sorted]

    return knn_indices
