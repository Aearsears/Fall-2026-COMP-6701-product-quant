"""Timers, memory accounting, and benchmark rows for PQ experiments."""
import csv
import time
from pathlib import Path

import numpy as np

from src.adc import adc_search, build_adc_lut
from src.metrics import recall_at_k


ROW_FIELDS = (
    "method", "dataset", "n_database", "n_train", "dim", "m", "kstar",
    "code_bits", "k", "n_queries", "recall_at_k", "train_time_s",
    "encode_time_s", "index_time_s", "query_time_s", "ms_per_query",
    "lut_time_s", "scan_time_s", "codes_bytes", "codebook_bytes",
    "original_bytes", "ids_bytes", "database_bytes", "index_bytes",
    "total_bytes", "bytes_per_vector", "compression_ratio", "seed",
)


class Timer:
    """Measure elapsed wall-clock seconds."""

    def __enter__(self):
        self.elapsed = 0.0
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.start
        return False


def memory_report(codes, centroids, *, original=None, id_bytes=0):
    """Return stored bytes for the codes, the codebook, and optional data.

    codes:     (n, m) integer codes.
    centroids: (m, kstar, dsub) codebook.
    original:  the retained database array, or a byte count. None keeps none.
    id_bytes:  bytes stored per database entry for the vector identifier.
    """
    codes = np.asarray(codes)
    centroids = np.asarray(centroids)
    if codes.ndim != 2:
        raise ValueError("codes must have shape (n, m)")
    if centroids.ndim != 3:
        raise ValueError("centroids must have shape (m, kstar, dsub)")
    if codes.shape[1] != centroids.shape[0]:
        raise ValueError("codes and centroids must share m")
    n = len(codes)
    if n == 0:
        raise ValueError("codes must not be empty")
    m, kstar, dsub = centroids.shape
    if kstar < 1:
        raise ValueError("kstar must be at least 1")
    if id_bytes < 0:
        raise ValueError("id_bytes must not be negative")

    if original is None:
        original_bytes = 0
    elif isinstance(original, (int, np.integer)):
        original_bytes = int(original)
    else:
        original_bytes = np.asarray(original).nbytes

    codes_bytes = codes.nbytes
    codebook_bytes = centroids.nbytes
    ids_bytes = int(id_bytes) * n
    database_bytes = codes_bytes + ids_bytes
    index_bytes = codebook_bytes
    total_bytes = database_bytes + index_bytes + original_bytes
    dim = m * dsub
    return {
        "codes_bytes": codes_bytes,
        "codebook_bytes": codebook_bytes,
        "original_bytes": original_bytes,
        "ids_bytes": ids_bytes,
        "database_bytes": database_bytes,
        "index_bytes": index_bytes,
        "total_bytes": total_bytes,
        "code_bits": int(m * np.ceil(np.log2(kstar))),
        "bytes_per_vector": total_bytes / n,
        "compression_ratio": (n * dim * 4) / total_bytes,
    }


def benchmark_adc(codes, centroids, queries, ground_truth, k=10, *,
                  train_time_s=None, encode_time_s=None,
                  index_time_s=None, keep_original=False,
                  repeat=3, method="ADC", dataset="", seed=0,
                  id_bytes=0, n_train=0):
    """Run ADC, then return one flat result row for CSV output.

    index_time_s comes from train_time_s + encode_time_s when the caller
    passes both. An absent time stays None. n_train records the training
    set size because the codes do not show it. keep_original counts the
    database again as float32 vectors.
    """
    codes = np.asarray(codes)
    centroids = np.asarray(centroids)
    queries = np.asarray(queries)
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    n, dim, m, kstar = _shapes(codes, centroids, queries)
    _check_ground_truth(ground_truth, len(queries), k)
    if (index_time_s is None and train_time_s is not None
            and encode_time_s is not None):
        index_time_s = train_time_s + encode_time_s

    if len(queries):
        adc_search(codes, build_adc_lut(queries[0], centroids), k)

    indices = np.empty((len(queries), k), dtype=np.int64)
    passes = []
    for _ in range(repeat):
        lut_time = 0.0
        scan_time = 0.0
        for i, query in enumerate(queries):
            with Timer() as timer:
                lut = build_adc_lut(query, centroids)
            lut_time += timer.elapsed
            with Timer() as timer:
                indices[i], _ = adc_search(codes, lut, k)
            scan_time += timer.elapsed
        passes.append((lut_time + scan_time, lut_time, scan_time))
    passes.sort(key=lambda entry: entry[0])
    query_time_s, lut_time_s, scan_time_s = passes[len(passes) // 2]

    row = {
        "method": method,
        "dataset": dataset,
        "n_database": n,
        "n_train": int(n_train),
        "dim": dim,
        "m": m,
        "kstar": kstar,
        "k": k,
        "n_queries": len(queries),
        "recall_at_k": float(recall_at_k(indices, ground_truth, k)),
        "train_time_s": _time(train_time_s),
        "encode_time_s": _time(encode_time_s),
        "index_time_s": _time(index_time_s),
        "query_time_s": query_time_s,
        "ms_per_query": 1000.0 * query_time_s / max(len(queries), 1),
        "lut_time_s": lut_time_s,
        "scan_time_s": scan_time_s,
        "seed": seed,
    }
    original = n * dim * 4 if keep_original else None
    row.update(
        memory_report(codes, centroids, original=original, id_bytes=id_bytes))
    return _ordered(row)


def benchmark_exact(database, queries, ground_truth, k=10, repeat=3, *,
                    method="exact", dataset="", seed=0, query_chunk=8):
    """Run exact search, then return one flat result row for CSV output."""
    database = np.asarray(database)
    queries = np.asarray(queries)
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    if database.ndim != 2 or queries.ndim != 2:
        raise ValueError("database and queries must be 2-D")
    if database.shape[1] != queries.shape[1]:
        raise ValueError("database and queries need the same dimension")
    n, dim = database.shape
    _check_ground_truth(ground_truth, len(queries), k)

    if len(queries):
        _exact_knn(database, queries[:1], k, query_chunk=query_chunk)

    indices = None
    elapsed = []
    for _ in range(repeat):
        with Timer() as timer:
            indices = _exact_knn(database, queries, k, query_chunk=query_chunk)
        elapsed.append(timer.elapsed)

    query_time_s = float(np.median(elapsed))
    total_bytes = database.nbytes
    row = {
        "method": method,
        "dataset": dataset,
        "n_database": n,
        "n_train": 0,
        "dim": dim,
        "m": 0,
        "kstar": 0,
        "code_bits": 8 * database.dtype.itemsize * dim,
        "k": k,
        "n_queries": len(queries),
        "recall_at_k": float(recall_at_k(indices, ground_truth, k)),
        "train_time_s": None,
        "encode_time_s": None,
        "index_time_s": None,
        "query_time_s": query_time_s,
        "ms_per_query": 1000.0 * query_time_s / max(len(queries), 1),
        "lut_time_s": None,
        "scan_time_s": None,
        "codes_bytes": 0,
        "codebook_bytes": 0,
        "original_bytes": 0,
        "ids_bytes": 0,
        "database_bytes": total_bytes,
        "index_bytes": 0,
        "total_bytes": total_bytes,
        "bytes_per_vector": total_bytes / max(n, 1),
        "compression_ratio": 1.0,
        "seed": seed,
    }
    return _ordered(row)


def write_row(path, row):
    """Append one benchmark row. Write the header on the first row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(_ordered(row))


# temp helper until exact_nn is chunked
def _exact_knn(database, queries, k, *, query_chunk=8, db_chunk=65536):
    """Return (q, k) exact neighbor indices. float64 accumulation."""
    database = np.asarray(database)
    queries = np.asarray(queries)
    if database.ndim != 2 or queries.ndim != 2:
        raise ValueError("database and queries must be 2-D")
    if database.shape[1] != queries.shape[1]:
        raise ValueError("database and queries need the same dimension")
    n = database.shape[0]
    if not 1 <= k <= n:
        raise ValueError("k must be in 1..n")
    if query_chunk < 1 or db_chunk < 1:
        raise ValueError("chunk sizes must be at least 1")

    out = np.empty((len(queries), k), dtype=np.int64)
    db_norm = np.empty(n, dtype=np.float64)
    for d_start in range(0, n, db_chunk):
        d_stop = min(d_start + db_chunk, n)
        chunk = np.asarray(database[d_start:d_stop], dtype=np.float64)
        db_norm[d_start:d_stop] = np.sum(chunk * chunk, axis=1)

    dist = np.empty((min(query_chunk, len(queries)), n), dtype=np.float64)
    for q_start in range(0, len(queries), query_chunk):
        q_stop = min(q_start + query_chunk, len(queries))
        q = np.asarray(queries[q_start:q_stop], dtype=np.float64)
        block = dist[:q_stop - q_start]
        q2 = np.sum(q * q, axis=1)
        for d_start in range(0, n, db_chunk):
            d_stop = min(d_start + db_chunk, n)
            db = np.asarray(database[d_start:d_stop], dtype=np.float64)
            block[:, d_start:d_stop] = (
                q2[:, None] + db_norm[d_start:d_stop][None, :]
                - 2.0 * (q @ db.T))
        part = np.argpartition(block, k - 1, axis=1)[:, :k]
        values = np.take_along_axis(block, part, axis=1)
        order = np.argsort(values, axis=1, kind="stable")
        out[q_start:q_stop] = np.take_along_axis(part, order, axis=1)
    return out


def _ordered(row):
    """Return the row with the fixed CSV key order."""
    return {name: row[name] for name in ROW_FIELDS}


def _time(value):
    """Return a float time, or None when the time is absent."""
    return None if value is None else float(value)


def _check_ground_truth(ground_truth, n_queries, k):
    ground_truth = np.asarray(ground_truth)
    if ground_truth.ndim != 2 or ground_truth.shape[0] != n_queries:
        raise ValueError("ground_truth must have shape (q, >= k)")
    if ground_truth.shape[1] < k:
        raise ValueError("ground_truth needs at least k columns")


def _shapes(codes, centroids, queries):
    if centroids.ndim != 3:
        raise ValueError("centroids must have shape (m, kstar, dsub)")
    m, kstar, dsub = centroids.shape
    if codes.ndim != 2 or codes.shape[1] != m:
        raise ValueError("codes must have shape (n, m)")
    if queries.ndim != 2 or queries.shape[1] != m * dsub:
        raise ValueError(f"queries must have shape (q, {m * dsub})")
    return len(codes), m * dsub, m, kstar
