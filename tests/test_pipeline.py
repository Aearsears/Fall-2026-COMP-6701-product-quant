"""Pipeline tests for ADC, recall, benchmark rows, and CSV output.

Run with: python -m unittest tests.test_pipeline -v
The SIFT test runs only when data/ has the prepared .npy files.
"""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.adc import adc_search_batch, reconstruct
from src.benchmark import (
    benchmark_adc, benchmark_exact, memory_report, write_row)
from src.metrics import recall_at_k
from src.product_quantization import encode_pq, train_pq


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _brute_force(data, queries, k):
    """Independent reference for exact neighbor indices."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for i, query in enumerate(queries):
        out[i] = np.argsort(((data - query) ** 2).sum(axis=1))[:k]
    return out


class TestRecall(unittest.TestCase):
    def test_exact_match(self):
        truth = np.array([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(recall_at_k(truth, truth, k=3), 1.0)

    def test_no_overlap(self):
        predicted = np.array([[7, 8, 9]])
        truth = np.array([[1, 2, 3]])
        self.assertEqual(recall_at_k(predicted, truth, k=3), 0.0)

    def test_partial_overlap_and_k_limit(self):
        predicted = np.array([[5, 1, 2]])
        truth = np.array([[1, 2, 3]])
        self.assertEqual(recall_at_k(predicted, truth, k=2), 0.5)
        with self.assertRaises(ValueError):
            recall_at_k(predicted, truth, k=0)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.n, self.dim, self.m, self.kstar = 200, 32, 4, 16
        self.data = rng.normal(size=(self.n, self.dim)).astype(np.float32)
        self.queries = rng.normal(size=(10, self.dim)).astype(np.float32)
        training = rng.normal(size=(400, self.dim)).astype(np.float32)
        self.centroids = train_pq(training, self.m, self.kstar, random_state=2)
        self.codes = encode_pq(self.data, self.centroids)
        self.truth = _brute_force(self.data, self.queries, k=10)

    def test_codes_are_valid(self):
        self.assertEqual(self.codes.shape, (self.n, self.m))
        self.assertEqual(self.codes.dtype, np.uint8)
        self.assertLess(int(self.codes.max()), self.kstar)

    def test_benchmark_row_and_memory(self):
        row = benchmark_adc(
            self.codes, self.centroids, self.queries, self.truth,
            k=10, train_time_s=0.3, encode_time_s=0.2, repeat=1)
        self.assertGreater(row["recall_at_k"], 0.0)
        self.assertLessEqual(row["recall_at_k"], 1.0)
        self.assertEqual(row["codes_bytes"], self.codes.nbytes)
        self.assertEqual(row["codebook_bytes"], self.centroids.nbytes)
        self.assertEqual(row["original_bytes"], 0)
        self.assertEqual(row["ids_bytes"], 0)
        self.assertEqual(row["database_bytes"], self.codes.nbytes)
        self.assertEqual(row["index_bytes"], self.centroids.nbytes)
        self.assertEqual(
            row["total_bytes"], self.codes.nbytes + self.centroids.nbytes)
        self.assertAlmostEqual(row["index_time_s"], 0.5)
        self.assertGreaterEqual(row["query_time_s"], 0.0)
        self.assertGreaterEqual(row["lut_time_s"], 0.0)
        self.assertGreaterEqual(row["scan_time_s"], 0.0)
        self.assertAlmostEqual(
            row["lut_time_s"] + row["scan_time_s"], row["query_time_s"])
        self.assertEqual(row["code_bits"], self.m * 4)
        self.assertEqual(row["n_train"], 0)
        self.assertEqual(row["dataset"], "")
        self.assertEqual(row["seed"], 0)

        no_times = benchmark_adc(
            self.codes, self.centroids, self.queries, self.truth,
            k=10, repeat=1)
        self.assertIsNone(no_times["index_time_s"])
        self.assertIsNone(no_times["train_time_s"])

    def test_memory_uses_actual_dtypes(self):
        report = memory_report(self.codes, self.centroids, id_bytes=4)
        self.assertEqual(report["codes_bytes"], self.codes.nbytes)
        self.assertEqual(report["codebook_bytes"], self.centroids.nbytes)
        self.assertEqual(report["ids_bytes"], 4 * self.n)
        self.assertEqual(
            report["database_bytes"], self.codes.nbytes + 4 * self.n)

        rng = np.random.default_rng(4)
        wide = rng.normal(
            size=(self.m, 257, self.dim // self.m)).astype(np.float32)
        wide_codes = rng.integers(
            0, 257, size=(self.n, self.m), dtype=np.uint16)
        wide_report = memory_report(wide_codes, wide, id_bytes=4)
        self.assertEqual(wide_codes.dtype, np.uint16)
        self.assertEqual(wide_report["codes_bytes"], wide_codes.nbytes)
        self.assertEqual(wide_report["codes_bytes"], 2 * report["codes_bytes"])
        self.assertEqual(wide_report["codebook_bytes"], wide.nbytes)
        self.assertEqual(wide_report["ids_bytes"], 4 * self.n)
        self.assertEqual(wide_report["code_bits"], self.m * 9)

        with_original = memory_report(
            self.codes, self.centroids, original=self.data)
        self.assertEqual(with_original["original_bytes"], self.data.nbytes)
        self.assertEqual(
            with_original["total_bytes"],
            self.codes.nbytes + self.centroids.nbytes + self.data.nbytes)
        self.assertAlmostEqual(
            with_original["compression_ratio"],
            (self.n * self.dim * 4) / with_original["total_bytes"])

    def test_exact_row_matches_adc_schema(self):
        adc_row = benchmark_adc(
            self.codes, self.centroids, self.queries, self.truth,
            k=10, repeat=1)
        exact_row = benchmark_exact(
            self.data, self.queries, self.truth, k=10, repeat=1)

        self.assertEqual(list(exact_row), list(adc_row))
        self.assertGreater(exact_row["recall_at_k"], 0.99)
        self.assertEqual(exact_row["total_bytes"], self.data.nbytes)
        self.assertEqual(exact_row["database_bytes"], self.data.nbytes)
        self.assertEqual(exact_row["index_bytes"], 0)
        self.assertEqual(exact_row["m"], 0)
        self.assertEqual(exact_row["kstar"], 0)
        self.assertEqual(
            exact_row["code_bits"], 8 * self.data.dtype.itemsize * self.dim)
        self.assertEqual(exact_row["compression_ratio"], 1.0)
        self.assertIsNone(exact_row["index_time_s"])

    def test_csv_round_trip(self):
        rows = [
            benchmark_adc(
                self.codes, self.centroids, self.queries, self.truth,
                k=10, repeat=1),
            benchmark_exact(
                self.data, self.queries, self.truth, k=10, repeat=1),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            for row in rows:
                write_row(path, row)
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames
                loaded = list(reader)

        self.assertEqual(fieldnames, list(rows[0]))
        self.assertEqual(len(loaded), 2)
        for loaded_row, row in zip(loaded, rows):
            self.assertEqual(set(loaded_row), set(row))
            for key, value in row.items():
                if value is None:
                    self.assertEqual(loaded_row[key], "")
                elif isinstance(value, str):
                    self.assertEqual(loaded_row[key], value)
                else:
                    self.assertAlmostEqual(
                        float(loaded_row[key]), float(value), places=6)


@unittest.skipUnless(
    all((DATA_DIR / name).is_file() for name in
        ("sift1m_database.npy", "sift1m_queries.npy")), "prepare data/ first")
class TestSIFTPipeline(unittest.TestCase):
    def test_adc_smoke(self):
        source = np.load(DATA_DIR / "sift1m_database.npy", mmap_mode="r")
        if len(source) < 3024:
            self.skipTest("need 2000 database and 1024 disjoint training rows")
        database, training = source[:2000], source[2000:3024]
        queries = np.load(
            DATA_DIR / "sift1m_queries.npy", mmap_mode="r")[:20]
        database = np.asarray(database, dtype=np.float32)
        queries = np.asarray(queries, dtype=np.float32)
        truth = _brute_force(database, queries, k=10)

        centroids = train_pq(training, m=8, kstar=16)
        codes = encode_pq(database, centroids)
        indices, distances = adc_search_batch(
            codes, centroids, queries, k=10)
        decoded = reconstruct(codes, centroids)
        expected = ((decoded[indices] - queries[:, None, :]) ** 2).sum(axis=2)
        np.testing.assert_allclose(distances, expected, rtol=1e-4, atol=1e-3)

        row = benchmark_adc(
            codes, centroids, queries, truth, k=10, repeat=1)
        self.assertGreater(row["recall_at_k"], 0.0)


if __name__ == "__main__":
    unittest.main()
