"""Compare exact search and PQ+ADC on recorded SIFT subsets (CPU)."""

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import os

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.adc import adc_search_batch, build_adc_lut, reconstruct
from src.benchmark import _exact_knn
from src.metrics import recall_at_k
from src.product_quantization import encode_pq, train_pq


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def source_hashes():
    names = ("adc.py", "benchmark.py", "kmeans.py",
             "product_quantization.py", "metrics.py")
    return {
        name: hashlib.sha256((PROJECT / "src" / name).read_bytes()).hexdigest()
        for name in names
    }


# Read the command-line settings before the experiment starts.
def read_settings():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-size", type=int, default=2000)
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--query-start", type=int, default=0,
                        help="First query row (zero-based).")
    parser.add_argument("--train-start", type=int, default=None,
                        help="First training row; defaults to database size. Fix across size comparisons.")
    parser.add_argument("--m", type=int, nargs="+", default=[8])
    parser.add_argument("--kstar", type=int, nargs="+", default=[16, 256])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiment", choices=("paired_pilot", "compression", "scalability", "held_out"),
                        default="paired_pilot")
    args = parser.parse_args()
    if args.query_start < 0 or args.queries < 1:
        parser.error("--query-start must be nonnegative and --queries must be positive")
    if args.train_start is not None and args.train_start < args.database_size:
        parser.error("--train-start must be at least --database-size (disjoint sets)")
    return args


def load_vectors(args):
    """1. Select the database, separate training examples, and queries."""
    source = np.load(PROJECT / "data/sift1m_database.npy", mmap_mode="r")
    query_source = np.load(PROJECT / "data/sift1m_queries.npy", mmap_mode="r")
    training_start = args.database_size if args.train_start is None else args.train_start
    training_end = training_start + args.train_size
    database = source[:args.database_size].copy()
    training = source[training_start:training_end].copy()
    query_end = args.query_start + args.queries
    if query_end > len(query_source):
        raise SystemExit(f"Query rows [{args.query_start}:{query_end}] exceed the {len(query_source)} available rows.")
    queries = query_source[args.query_start:query_end].copy()
    print(f"Database: {len(database)}, training: {len(training)}, "
          f"queries: {len(queries)}", flush=True)
    return database, training, queries


def find_true_neighbors(database, queries):
    """2. Calculate the true ten nearest neighbours for each query."""
    database64 = database.astype(np.float64)

    # Compute distances directly; put smaller row indices first for equal distances.
    reference_distances = np.stack([
        np.sum((database64 - query.astype(np.float64)) ** 2, axis=1)
        for query in queries
    ])
    truth = np.argsort(reference_distances, axis=1, kind="stable")[:, :10]
    return truth, reference_distances


def train_and_encode(training, database, parts, centroids, seed):
    """3–4. Learn representative parts, then replace database parts with IDs."""
    # Warm up once so the measured build is not the first call.
    warm_book = train_pq(training, parts, centroids, random_state=seed)
    encode_pq(database, warm_book)

    # Step 3: learn the representatives (the codebook).
    start = time.perf_counter()
    book = train_pq(training, parts, centroids, random_state=seed)
    trained = time.perf_counter()

    # Step 4: encode the database using that codebook.
    codes = encode_pq(database, book)
    encoded = time.perf_counter()
    times = (trained - start, encoded - trained, encoded - start)
    return codes, book, times


def prepare_searches(args, database, training, queries):
    """Prepare exact search and each requested PQ configuration."""
    methods = {"exact": lambda: _exact_knn(database, queries, 10)}
    storage = {"exact": database.nbytes}
    build_times = {"exact": (None, None, None)}
    models = {}
    model_settings = {}
    for subspaces, centers in itertools.product(args.m, args.kstar):
        name = f"ADC_m{subspaces}_K{centers}"
        print(f"Preparing {name}", flush=True)
        codes, book, times = train_and_encode(
            training, database, subspaces, centers, args.seed)
        models[name] = (codes, book)
        model_settings[name] = (subspaces, centers)
        methods[name] = (
            lambda codes=codes, book=book:
            adc_search_batch(codes, book, queries, 10)[0]
        )
        storage[name] = codes.nbytes + book.nbytes
        build_times[name] = times

    return methods, models, model_settings, storage, build_times


def time_searches(methods, queries):
    """5. Search once to warm up, then measure five full query batches."""
    # Both methods time complete batch calls. Loading, construction, reference
    # generation, validation and CSV writing are outside these intervals.
    for search in methods.values():
        search()
    method_names = list(methods)
    timing_rows = []
    predictions = {}
    for repeat in range(5):
        offset = repeat % len(method_names)
        order = method_names[offset:] + method_names[:offset]
        for position, name in enumerate(order, 1):
            start = time.perf_counter()
            result = methods[name]()
            elapsed = time.perf_counter() - start
            assert result.shape == (len(queries), 10)
            if name in predictions:
                np.testing.assert_array_equal(result, predictions[name])
            predictions[name] = result
            timing_rows.append({
                "method": name, "repeat": repeat + 1, "order_in_round": position,
                "batch_time_s": elapsed, "ms_per_query": elapsed * 1000 / len(queries),
            })

    return predictions, timing_rows


def check_searches(models, queries, predictions, reference_distances, truth):
    """Check calculated distances independently, outside search timing."""
    # Check distance correctness and characterize ties outside the timing loop.
    exact_ids = predictions["exact"]
    np.testing.assert_allclose(
        np.take_along_axis(reference_distances, exact_ids, axis=1),
        np.sort(reference_distances, axis=1)[:, :10], rtol=0, atol=1e-8)
    diagnostics = {}
    for name, (codes, book) in models.items():
        ids, distances = adc_search_batch(codes, book, queries, 10)
        decoded = reconstruct(codes, book).astype(np.float64)
        direct = np.sum((decoded[ids] - queries[:, None, :]) ** 2, axis=2)
        np.testing.assert_allclose(distances, direct, rtol=1e-4, atol=1e-3)
        boundary_ties = 0
        changed_sets = 0
        ordered_predictions = []
        for query, current in zip(queries, ids):
            lut = build_adc_lut(query, book)
            all_distances = np.zeros(len(codes), dtype=lut.dtype)
            for subspace in range(book.shape[0]):
                all_distances += lut[subspace, codes[:, subspace]]
            np.testing.assert_allclose(
                all_distances[current], np.sort(all_distances)[:10], rtol=0, atol=0)
            ordered = np.lexsort((np.arange(len(codes)), all_distances))[:10]
            threshold = all_distances[ordered[-1]]
            less = np.count_nonzero(all_distances < threshold)
            less_equal = np.count_nonzero(all_distances <= threshold)
            boundary_ties += int(less < 10 < less_equal)
            changed_sets += int(set(current) != set(ordered))
            ordered_predictions.append(ordered)
        diagnostics[name] = {
            "queries_with_cutoff_ties": boundary_ties,
            "sets_changed_by_explicit_ID_rule": changed_sets,
            "ID_ordered_recall_at_10": recall_at_k(
                np.asarray(ordered_predictions), truth, 10),
            "reconstruction_distance_check": "passed",
        }

    return diagnostics


def compare_results(args, database, training, queries, methods, model_settings,
                    storage, build_times, predictions, truth, timing_rows):
    """6. Compare accuracy, search time, construction time, and bytes."""
    summaries = []
    for name in methods:
        timings = [r["ms_per_query"] for r in timing_rows if r["method"] == name]
        times = build_times[name]
        summaries.append({
            "method": name, "n_database": len(database),
            "n_train": 0 if name == "exact" else len(training),
            "n_queries": len(queries), "dim": 128,
            "m": 0 if name == "exact" else model_settings[name][0],
            "kstar": 0 if name == "exact" else model_settings[name][1],
            "top_k": 10, "seed": args.seed, "query_repeats": 5,
            "median_ms_per_query": statistics.median(timings),
            "min_ms_per_query": min(timings), "max_ms_per_query": max(timings),
            "recall_at_10": recall_at_k(predictions[name], truth, 10),
            "train_time_s": times[0], "encode_time_s": times[1], "index_time_s": times[2],
            "total_representation_bytes": storage[name],
        })

    return summaries


def save_results(args, started, commit, before_hashes, database, training,
                 queries, diagnostics, summaries, timing_rows):
    """Save the comparison, individual timings, and reproduction details."""
    training_start = args.database_size if args.train_start is None else args.train_start
    training_end = training_start + args.train_size
    out = PROJECT / "results" / (
        f"{args.experiment}_n{args.database_size}_train{args.train_size}_"
        f"seed{args.seed}_{started:%Y%m%dT%H%M%SZ}_{time.time_ns()}"
    )
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "started_utc": started.isoformat(), "commit": commit,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_status_before_outputs": subprocess.check_output(
            ["git", "status", "--short"], cwd=PROJECT, text=True),
        "source_sha256": before_hashes,
        "python": sys.version, "python_executable": sys.executable,
        "numpy": np.__version__, "platform": platform.platform(),
        "machine": platform.machine(), "experiment": args.experiment,
        "m_values": args.m, "kstar_values": args.kstar, "seed": args.seed,
        "database_slice": f"0:{args.database_size}",
        "training_slice": f"{training_start}:{training_end}",
        "queries_slice": f"{args.query_start}:{args.query_start + len(queries)}", "query_repeats": 5,
        "timing": (f"full {len(queries)}-query call, one full-batch warmup "
                   "per method; rotating order"),
        "excluded_from_query_time": [
            "loading", "training", "encoding", "reference generation",
            "recall calculation", "diagnostics", "file writing"],
        "construction": "one measured build after warmup; not a five-repeat construction median",
        "reference": "independent float64 direct squared differences; stable row-ID tie order",
        "exact_implementation": "src.benchmark._exact_knn, float64",
        "ADC_implementation": "src.adc.adc_search_batch, float32, chunk=None",
        "storage": "database payload for exact; codes plus codebooks for ADC; no extra IDs/metadata",
        "known_issue": "ADC ID tie selection unresolved; preliminary results",
        "thread_environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "data_slice_sha256": {
            name: hashlib.sha256(array.tobytes()).hexdigest()
            for name, array in (("database", database), ("training", training), ("queries", queries))
        },
        "tie_diagnostics": diagnostics,
    }
    write_csv(out / "query_repeats.csv", timing_rows)
    write_csv(out / "summary.csv", summaries)
    metadata["installed_packages"] = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True)
    with contextlib.redirect_stdout(io.StringIO()) as stream:
        np.show_config()
    metadata["numpy_build"] = stream.getvalue()
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output_directory": str(out), "summary": summaries,
                      "tie_diagnostics": diagnostics}, indent=2))


def main():
    args = read_settings()
    started = datetime.now(timezone.utc)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    before_hashes = source_hashes()

    # 1. Load the vectors.
    database, training, queries = load_vectors(args)

    # 2. Find the correct answers using original vectors.
    truth, reference_distances = find_true_neighbors(database, queries)

    # 3. Train PQ and 4. encode the database for each setting.
    methods, models, settings, storage, build_times = prepare_searches(
        args, database, training, queries)

    # 5. Run exact search and ADC, measuring the same full-batch calls.
    predictions, timing_rows = time_searches(methods, queries)
    diagnostics = check_searches(
        models, queries, predictions, reference_distances, truth)

    # 6. Compare the answers, times, and stored bytes; save the measurements.
    summaries = compare_results(
        args, database, training, queries, methods, settings,
        storage, build_times, predictions, truth, timing_rows)
    save_results(args, started, commit, before_hashes, database, training,
                 queries, diagnostics, summaries, timing_rows)


if __name__ == "__main__":
    main()
