"""Run: python -m examples.pq_demo

Synthetic smoke demonstration of training -> encoding -> existing ADC/metrics.
The generated data are not SIFT, and these numbers are not final project results.
"""
import json

import numpy as np

from src.benchmark import Timer, benchmark_adc
from src.product_quantization import ProductQuantizer


def main():
    rng = np.random.default_rng(2026)
    training = rng.normal(size=(1024, 128)).astype(np.float32)
    database = rng.normal(size=(1000, 128)).astype(np.float32)
    queries = rng.normal(size=(20, 128)).astype(np.float32)

    pq = ProductQuantizer(m=8, k=256, seed=42, max_iter=10, batch_size=256)
    with Timer() as training_timer:
        pq.fit(training)
    with Timer() as encoding_timer:
        codes = pq.encode(database)

    # Small independent reference until the exact-search owner's module lands.
    truth = np.array([
        np.argsort(np.sum((database.astype(np.float64) - query) ** 2, axis=1),
                   kind="stable")[:10]
        for query in queries
    ])
    row = benchmark_adc(
        codes, pq.centroids, queries, truth, k=10,
        index_time_s=training_timer.elapsed + encoding_timer.elapsed)
    row.update(dataset="synthetic_normal_demo", data_seed=2026, training_seed=42,
               train_time_s=training_timer.elapsed, encode_time_s=encoding_timer.elapsed,
               centroid_shape=list(pq.centroids.shape), code_shape=list(codes.shape),
               iterations_per_subspace=pq.n_iter_)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
