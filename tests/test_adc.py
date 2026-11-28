"""Unit tests for ADC. Run with: python -m unittest tests.test_adc -v"""
import unittest

import numpy as np

from src.adc import adc_search, adc_search_batch, build_adc_lut, reconstruct


class TestADC(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.m, self.kstar, self.dsub = 4, 8, 3
        self.dim = self.m * self.dsub
        self.centroids = rng.normal(
            size=(self.m, self.kstar, self.dsub)).astype(np.float32)
        self.codes = rng.integers(
            0, self.kstar, size=(50, self.m), dtype=np.uint8)
        self.queries = rng.normal(
            size=(3, self.dim)).astype(np.float32)

    def test_lut_matches_direct_distance(self):
        for query in self.queries:
            lut = build_adc_lut(query, self.centroids)
            self.assertEqual(lut.shape, (self.m, self.kstar))
            self.assertEqual(lut.dtype, np.float32)
            sub = query.reshape(self.m, self.dsub)
            for j in range(self.m):
                diff = self.centroids[j] - sub[j]
                expected = (diff * diff).sum(axis=1)
                np.testing.assert_allclose(
                    lut[j], expected, rtol=1e-4, atol=1e-3)
            reference = build_adc_lut(query, self.centroids, dtype=np.float64)
            self.assertEqual(reference.dtype, np.float64)
            np.testing.assert_allclose(reference, lut, rtol=1e-4, atol=1e-3)

    def test_distance_matches_reconstruction(self):
        decoded = reconstruct(self.codes, self.centroids)
        for query in self.queries:
            lut = build_adc_lut(query, self.centroids)
            indices, distances = adc_search(self.codes, lut, k=5)
            expected = ((decoded[indices] - query) ** 2).sum(axis=1)
            np.testing.assert_allclose(
                distances, expected, rtol=1e-4, atol=1e-3)

        indices, distances = adc_search_batch(
            self.codes, self.centroids, self.queries, k=5)
        for i, query in enumerate(self.queries):
            expected = ((decoded[indices[i]] - query) ** 2).sum(axis=1)
            np.testing.assert_allclose(
                distances[i], expected, rtol=1e-4, atol=1e-3)

    def test_topk_matches_brute_force_on_reconstruction(self):
        decoded = reconstruct(self.codes, self.centroids)
        query = self.queries[0]
        lut = build_adc_lut(query, self.centroids)
        indices, distances = adc_search(self.codes, lut, k=5)
        brute = ((decoded - query) ** 2).sum(axis=1)
        expected = np.argsort(brute)[:5]
        self.assertEqual(set(indices.tolist()), set(expected.tolist()))
        self.assertTrue(np.all(np.diff(distances) >= 0))

    def test_batch_matches_single_query(self):
        indices, distances = adc_search_batch(
            self.codes, self.centroids, self.queries, k=7)
        self.assertEqual(indices.shape, (3, 7))
        self.assertEqual(distances.shape, (3, 7))
        for i, query in enumerate(self.queries):
            lut = build_adc_lut(query, self.centroids)
            one_idx, one_dist = adc_search(self.codes, lut, k=7)
            np.testing.assert_array_equal(indices[i], one_idx)
            np.testing.assert_allclose(distances[i], one_dist)

    def test_empty_query_batch(self):
        empty = np.empty((0, self.dim), dtype=np.float32)
        indices, distances = adc_search_batch(
            self.codes, self.centroids, empty, k=5)
        self.assertEqual(indices.shape, (0, 5))
        self.assertEqual(distances.shape, (0, 5))

    def test_k_edges(self):
        lut = build_adc_lut(self.queries[0], self.centroids)
        one_idx, _ = adc_search(self.codes, lut, k=1)
        all_idx, _ = adc_search(self.codes, lut, k=len(self.codes))
        self.assertEqual(len(one_idx), 1)
        self.assertEqual(len(all_idx), len(self.codes))

    def test_bad_inputs(self):
        lut = build_adc_lut(self.queries[0], self.centroids)
        with self.assertRaises(ValueError):
            adc_search(self.codes, lut, k=0)
        with self.assertRaises(ValueError):
            adc_search(self.codes, lut, k=len(self.codes) + 1)
        with self.assertRaises(ValueError):
            adc_search(self.codes[:, :2], lut, k=5)
        with self.assertRaises(ValueError):
            adc_search(self.codes, lut, k=5, chunk=0)
        with self.assertRaises(ValueError):
            adc_search(self.codes, lut.astype(np.int32), k=5)
        with self.assertRaises(ValueError):
            adc_search(self.codes.astype(np.float32), lut, k=5)
        bad_codes = self.codes.copy()
        bad_codes[0, 0] = 200
        with self.assertRaises(ValueError):
            adc_search(bad_codes, lut, k=5)
        with self.assertRaises(ValueError):
            reconstruct(bad_codes, self.centroids)
        with self.assertRaises(ValueError):
            build_adc_lut(self.queries[0][:-1], self.centroids)
        with self.assertRaises(ValueError):
            build_adc_lut(self.queries[0], self.centroids, dtype=np.int32)

    def test_uint16_codes(self):
        rng = np.random.default_rng(3)
        m, kstar, dsub = 4, 300, 3
        centroids = rng.normal(size=(m, kstar, dsub)).astype(np.float32)
        codes = rng.integers(0, kstar, size=(60, m), dtype=np.uint16)
        query = rng.normal(size=m * dsub).astype(np.float32)
        self.assertEqual(codes.dtype, np.uint16)
        self.assertLess(int(codes.max()), kstar)

        lut = build_adc_lut(query, centroids)
        indices, distances = adc_search(codes, lut, k=5)
        decoded = reconstruct(codes, centroids)
        expected = ((decoded[indices] - query) ** 2).sum(axis=1)
        np.testing.assert_allclose(distances, expected, rtol=1e-4, atol=1e-3)

    def test_tie_break_is_deterministic(self):
        centroids = np.zeros(
            (self.m, self.kstar, self.dsub), dtype=np.float32)
        codes = np.zeros((20, self.m), dtype=np.uint8)
        query = np.zeros(self.dim, dtype=np.float32)
        lut = build_adc_lut(query, centroids)

        indices, distances = adc_search(codes, lut, k=5)
        np.testing.assert_array_equal(indices, np.arange(5))
        np.testing.assert_array_equal(distances, np.zeros(5))
        chunked, _ = adc_search(codes, lut, k=5, chunk=1)
        np.testing.assert_array_equal(chunked, np.arange(5))

    def test_chunked_scan_matches_full(self):
        lut = build_adc_lut(self.queries[0], self.centroids)
        full_idx, full_dist = adc_search(self.codes, lut, k=7)
        for chunk in (1, 7, len(self.codes)):
            indices, distances = adc_search(
                self.codes, lut, k=7, chunk=chunk)
            np.testing.assert_array_equal(indices, full_idx)
            np.testing.assert_array_equal(distances, full_dist)

        strided = self.codes[::2]
        self.assertFalse(strided.flags.c_contiguous)
        np.testing.assert_array_equal(
            adc_search(strided, lut, k=7)[0],
            adc_search(np.ascontiguousarray(strided), lut, k=7)[0])


if __name__ == "__main__":
    unittest.main()
