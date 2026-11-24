"""Pipeline tests for ADC, recall, and benchmark rows.

Run with: python -m unittest tests.test_pipeline -v
The SIFT test runs only when data/ has the prepared .npy files.
"""
from pathlib import Path
import unittest

import numpy as np

from src.benchmark import Timer, benchmark_adc, memory_report
from src.metrics import recall_at_k
from src.product_quantization import ProductQuantizer


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _brute_force(data, queries, k):
    """Independent reference for exact neighbor indices."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for i, query in enumerate(queries):
        out[i] = np.argsort(((data - query) ** 2).sum(axis=1), kind="stable")[:k]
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
        # Codebook learning uses independent samples, not the database/query rows.
        training = rng.normal(size=(400, self.dim)).astype(np.float32)
        self.pq = ProductQuantizer(
            m=self.m, k=self.kstar, seed=2, max_iter=10).fit(training)
        self.centroids = self.pq.centroids
        self.codes = self.pq.encode(self.data)
        self.truth = _brute_force(self.data, self.queries, k=10)

    def test_codes_are_valid(self):
        self.assertEqual(self.codes.shape, (self.n, self.m))
        self.assertEqual(self.codes.dtype, np.uint8)
        self.assertLess(int(self.codes.max()), self.kstar)

    def test_benchmark_row_and_memory(self):
        row = benchmark_adc(
            self.codes, self.centroids, self.queries, self.truth,
            k=10, index_time_s=0.5, repeat=1)
        self.assertGreater(row["recall_at_k"], 0.0)
        self.assertLessEqual(row["recall_at_k"], 1.0)
        self.assertEqual(row["codes_bytes"], self.n * self.m)
        self.assertEqual(row["codebook_bytes"], self.kstar * self.dim * 4)
        self.assertEqual(row["original_bytes"], 0)
        self.assertEqual(row["total_bytes"], row["codes_bytes"] + row["codebook_bytes"])
        self.assertEqual(row["index_time_s"], 0.5)
        self.assertGreaterEqual(row["query_time_s"], 0.0)

    def test_memory_report_with_originals(self):
        report = memory_report(
            self.n, self.dim, self.m, self.kstar, keep_original=True)
        self.assertEqual(report["original_bytes"], self.n * self.dim * 4)
        self.assertAlmostEqual(
            report["bytes_per_vector"], report["total_bytes"] / self.n)

    def test_timer(self):
        with Timer() as timer:
            pass
        self.assertGreaterEqual(timer.elapsed, 0.0)


@unittest.skipUnless(
    all((DATA_DIR / name).is_file() for name in
        ("sift1m_database.npy", "sift1m_queries.npy")), "prepare data/ first")
class TestSIFTPipeline(unittest.TestCase):
    def test_adc_smoke(self):
        # A small integration check, not a final SIFT benchmark configuration.
        source = np.load(DATA_DIR / "sift1m_database.npy", mmap_mode="r")
        if len(source) < 3024:
            self.skipTest("need 2000 database and 1024 disjoint training rows")
        database = np.asarray(source[:2000], dtype=np.float32)
        training = np.asarray(source[2000:3024], dtype=np.float32)
        queries = np.asarray(np.load(
            DATA_DIR / "sift1m_queries.npy", mmap_mode="r")[:20], dtype=np.float32)
        # Full SIFT1M ground truth is invalid for this smaller database.
        truth = _brute_force(database, queries, k=10)
        with Timer() as build_timer:
            pq = ProductQuantizer(m=8, k=16, seed=0, max_iter=5).fit(training)
            codes = pq.encode(database)
        row = benchmark_adc(
            codes, pq.centroids, queries, truth, k=10, repeat=1,
            index_time_s=build_timer.elapsed)
        print(row)
        self.assertGreater(row["recall_at_k"], 0.0)


if __name__ == "__main__":
    unittest.main()
