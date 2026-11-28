"""ADC benchmark on SIFT1M: train, encode, search, and write one CSV row.

The training slice is disjoint from the searched database. The provided
ground truth indexes the full database, so the script recomputes it with an
exact search on the reduced database. The script prints one log line for
each step.
"""
import argparse
import contextlib
import threading
import time
from pathlib import Path

import numpy as np

from src.benchmark import Timer, _exact_knn, benchmark_adc, write_row
from src.product_quantization import encode_pq, train_pq


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--m", type=int, default=8)
    parser.add_argument("--kstar", type=int, default=256)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--train-size", type=int, default=100_000)
    parser.add_argument("--database-size", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--id-bytes", type=int, default=4)
    parser.add_argument(
        "--out", type=Path, default=Path("results/adc_benchmark.csv"))
    return parser.parse_args()


def log(message):
    """Print one progress line with the local time."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@contextlib.contextmanager
def progress(label, interval=15.0):
    """Log the start, a heartbeat, and the elapsed time of one step."""
    timer = Timer()
    done = threading.Event()
    start = time.perf_counter()

    def heartbeat():
        while not done.wait(interval):
            log(f"{label}... {time.perf_counter() - start:.0f} s")

    log(f"{label}...")
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        with timer:
            yield timer
    finally:
        done.set()
        thread.join()
        log(f"{label}: {timer.elapsed:.1f} s")


def load_data(data_dir, n_queries, k):
    """Load the database, queries, and the first k ground-truth columns."""
    database = np.load(data_dir / "sift1m_database.npy", mmap_mode="r")
    queries = np.load(data_dir / "sift1m_queries.npy", mmap_mode="r")
    truth = np.load(data_dir / "sift1m_ground_truth.npy", mmap_mode="r")
    if not 0 < n_queries <= len(queries):
        raise SystemExit(f"--queries must be in 1..{len(queries)}")
    if not 0 < k <= truth.shape[1]:
        raise SystemExit(f"--k must be in 1..{truth.shape[1]}")
    return (
        database,
        np.asarray(queries[:n_queries], dtype=np.float32),
        np.asarray(truth[:n_queries, :k]),
    )


def main():
    args = parse_args()
    log("loading data")
    database, queries, truth = load_data(
        args.data_dir, args.queries, args.k)
    n_total, dim = database.shape
    if args.m < 1 or dim % args.m:
        raise SystemExit("--m must divide the vector dimension")
    if not 1 <= args.kstar <= 256:
        raise SystemExit("--kstar must be in 1..256 for uint8 codes")
    if not 1 <= args.train_size < n_total:
        raise SystemExit(f"--train-size must be in 1..{n_total - 1}")
    if args.repeat < 1:
        raise SystemExit("--repeat must be positive")
    if args.id_bytes < 0:
        raise SystemExit("--id-bytes must not be negative")

    limit = n_total - args.train_size
    if args.database_size is None:
        database_size = limit
    elif 1 <= args.database_size <= limit:
        database_size = args.database_size
    else:
        raise SystemExit(f"--database-size must be in 1..{limit}")

    training = np.asarray(database[-args.train_size:], dtype=np.float32)
    database = database[:database_size]
    log(f"database {len(database)} x {dim}, training {len(training)}, "
        f"queries {len(queries)}, m={args.m}, kstar={args.kstar}")

    with progress(f"ground truth: exact search on {len(database)} vectors"):
        truth = _exact_knn(database, queries, args.k)

    with progress(
            f"training m={args.m}, kstar={args.kstar} "
            f"on {len(training)} vectors") as timer:
        centroids = train_pq(
            training, args.m, args.kstar, random_state=args.seed)
    train_time_s = timer.elapsed

    with progress(f"encoding {len(database)} vectors") as timer:
        codes = encode_pq(database, centroids)
    encode_time_s = timer.elapsed

    with progress(
            f"search: {len(queries)} queries, repeat={args.repeat}"):
        row = benchmark_adc(
            codes, centroids, queries, truth, k=args.k,
            train_time_s=train_time_s, encode_time_s=encode_time_s,
            repeat=args.repeat, method="ADC", dataset="sift1m",
            seed=args.seed, id_bytes=args.id_bytes, n_train=len(training))

    write_row(args.out, row)

    for key, value in row.items():
        print(f"{key}: {value}")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
