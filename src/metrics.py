"""Recall metrics.

Temporary file. Felix owns this file.
Replace it with the metrics.py from the metrics branch.
Keep the recall_at_k signature.
"""
import numpy as np


def recall_at_k(predicted, ground_truth, k):
    """Return the mean recall at k over all queries.

    predicted:    (q, >= k) neighbor indices from the search method.
    ground_truth: (q, >= k) exact neighbor indices.
    """
    predicted = np.asarray(predicted)
    ground_truth = np.asarray(ground_truth)
    if predicted.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("predicted and ground_truth must be 2-D")
    if predicted.shape[0] != ground_truth.shape[0]:
        raise ValueError("predicted and ground_truth need the same query count")
    if k < 1:
        raise ValueError("k must be at least 1")
    if predicted.shape[1] < k or ground_truth.shape[1] < k:
        raise ValueError("not enough neighbor columns for k")
    if len(predicted) == 0:
        return 0.0

    total = 0.0
    for pred, truth in zip(predicted[:, :k], ground_truth[:, :k]):
        overlap = set(pred.tolist()) & set(truth.tolist())
        total += len(overlap) / k
    return total / len(predicted)
