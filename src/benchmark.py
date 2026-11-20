"""Timers, memory accounting, and one benchmark row for PQ experiments."""
import time

import numpy as np

from src.adc import adc_search_batch
from src.metrics import recall_at_k


class Timer:
    """Measure elapsed wall-clock seconds."""

    def __enter__(self):
        self.elapsed = 0.0
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.start
        return False


def memory_report(n, dim, m, kstar, keep_original=False):
    """Return stored bytes for codes, codebook, and optional originals."""
    if min(n, dim, m, kstar) < 1:
        raise ValueError("n, dim, m, and kstar must be positive")
    if dim % m:
        raise ValueError("dim must be divisible by m")

    codes_bytes = n * m
    codebook_bytes = kstar * dim * 4
    original_bytes = n * dim * 4 if keep_original else 0
    total_bytes = codes_bytes + codebook_bytes + original_bytes
    return {
        "codes_bytes": codes_bytes,
        "codebook_bytes": codebook_bytes,
        "original_bytes": original_bytes,
        "total_bytes": total_bytes,
        "bytes_per_vector": total_bytes / n,
    }


def benchmark_adc(codes, centroids, queries, ground_truth, k=10,
                  index_time_s=float("nan"), keep_original=False,
                  repeat=3, method="ADC"):
    """Run ADC, then return one flat result row for CSV output."""
    codes = np.asarray(codes)
    centroids = np.asarray(centroids, dtype=np.float32)
    queries = np.asarray(queries, dtype=np.float32)
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    n, dim, m, kstar = _shapes(codes, centroids, queries)

    if len(queries):
        adc_search_batch(codes, centroids, queries[:1], k)
    elapsed = []
    indices = None
    for _ in range(repeat):
        with Timer() as timer:
            indices, _ = adc_search_batch(codes, centroids, queries, k)
        elapsed.append(timer.elapsed)

    query_time_s = float(np.median(elapsed))
    row = {
        "method": method,
        "n_database": n,
        "dim": dim,
        "m": m,
        "kstar": kstar,
        "k": k,
        "n_queries": len(queries),
        "recall_at_k": float(recall_at_k(indices, ground_truth, k)),
        "index_time_s": float(index_time_s),
        "query_time_s": query_time_s,
        "ms_per_query": 1000.0 * query_time_s / max(len(queries), 1),
    }
    row.update(memory_report(n, dim, m, kstar, keep_original))
    return row


def _shapes(codes, centroids, queries):
    if centroids.ndim != 3:
        raise ValueError("centroids must have shape (m, kstar, dsub)")
    m, kstar, dsub = centroids.shape
    if codes.ndim != 2 or codes.shape[1] != m:
        raise ValueError("codes must have shape (n, m)")
    if queries.ndim != 2 or queries.shape[1] != m * dsub:
        raise ValueError(f"queries must have shape (q, {m * dsub})")
    return len(codes), m * dsub, m, kstar
