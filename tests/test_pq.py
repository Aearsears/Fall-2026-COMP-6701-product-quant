"""PQ learning, encoding and compatibility with the existing ADC implementation.

Run: python -m unittest tests.test_pq -v
"""
import unittest

import numpy as np

from src.adc import adc_search_batch, build_adc_lut, reconstruct
from src.benchmark import benchmark_adc
from src.product_quantization import ProductQuantizer, encode_pq, train_pq


class TestProductQuantizer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        # Independent training, database and query draws, same distribution.
        self.train = rng.normal(size=(80, 8)).astype(np.float32)
        self.database = rng.normal(size=(30, 8)).astype(np.float32)
        self.queries = rng.normal(size=(5, 8)).astype(np.float32)

    def make_model(self, **kwargs):
        options = dict(m=4, k=8, seed=7, max_iter=20, batch_size=13)
        options.update(kwargs)
        return ProductQuantizer(**options).fit(self.train)

    def test_codebooks_and_codes_contract(self):
        model = self.make_model()
        codes = model.encode(self.database)
        self.assertEqual(model.centroids.shape, (4, 8, 2))
        self.assertEqual(model.centroids.dtype, np.float32)
        self.assertIs(model.codebooks, model.centroids)
        self.assertEqual(codes.shape, (30, 4))
        self.assertEqual(codes.dtype, np.uint8)
        self.assertTrue(np.all(codes < 8))

    def test_functional_pq_uses_the_same_training_and_encoding(self):
        model = ProductQuantizer(m=4, k=8, seed=7).fit(self.train)
        codebooks = train_pq(self.train, m=4, kstar=8, random_state=7)
        np.testing.assert_array_equal(codebooks, model.centroids)
        codes = encode_pq(self.database, codebooks)
        self.assertEqual(codes.dtype, np.uint8)
        np.testing.assert_array_equal(codes, model.encode(self.database))

    def test_functional_encoding_keeps_codes_above_255(self):
        codebooks = np.arange(257, dtype=np.float32).reshape(1, 257, 1)
        codes = encode_pq([[255], [256]], codebooks)
        self.assertEqual(codes.dtype, np.uint16)
        np.testing.assert_array_equal(codes, [[255], [256]])

    def test_encoding_matches_direct_per_subspace_distances(self):
        model = self.make_model()
        codes = model.encode(self.database)
        expected = np.empty_like(codes)
        for i, row in enumerate(self.database.astype(np.float64)):
            for j in range(4):
                part = row[2*j:2*j+2]
                squared = ((model.centroids[j].astype(np.float64) - part)**2).sum(1)
                expected[i, j] = squared.argmin()
        np.testing.assert_array_equal(codes, expected)

    def test_reconstruction_matches_manual_lookup_and_adc(self):
        model = self.make_model()
        codes = model.encode(self.database)
        expected = np.array([
            np.concatenate([model.centroids[j, int(code)] for j, code in enumerate(row)])
            for row in codes
        ])
        decoded = model.reconstruct(codes)
        self.assertEqual(decoded.shape, self.database.shape)
        self.assertEqual(decoded.dtype, np.float32)
        np.testing.assert_array_equal(decoded, expected)
        np.testing.assert_array_equal(decoded, reconstruct(codes, model.centroids))

    def test_training_learns_means_not_just_sampled_rows(self):
        model = ProductQuantizer(m=4, k=1, seed=0).fit(self.train)
        expected = self.train.mean(0).reshape(4, 1, 2)
        np.testing.assert_allclose(model.centroids, expected, atol=2e-7)
        codes = model.encode(self.database)
        np.testing.assert_array_equal(codes, np.zeros((30, 4), dtype=np.uint8))

    def test_reproducibility_chunking_and_input_unchanged(self):
        before = self.train.copy()
        a = self.make_model()
        b = self.make_model()
        c = self.make_model(batch_size=1000)
        np.testing.assert_array_equal(self.train, before)
        np.testing.assert_array_equal(a.centroids, b.centroids)
        np.testing.assert_array_equal(a.encode(self.database), b.encode(self.database))
        np.testing.assert_allclose(a.centroids, c.centroids, atol=1e-6)
        np.testing.assert_array_equal(a.encode(self.database), c.encode(self.database))

    def test_all_adc_distances_match_decoded_oracle(self):
        model = self.make_model()
        codes = model.encode(self.database)
        decoded = model.reconstruct(codes).astype(np.float64)
        indices, distances = adc_search_batch(codes, model.centroids, self.queries, k=10)
        for i, query in enumerate(self.queries):
            oracle = ((decoded - query.astype(np.float64))**2).sum(1)
            lut = build_adc_lut(query, model.centroids)
            # Compare every coded vector, not just the ten returned neighbors.
            actual = np.array([sum(float(lut[j, code]) for j, code in enumerate(row))
                               for row in codes])
            np.testing.assert_allclose(actual, oracle, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(distances[i], oracle[indices[i]], rtol=1e-5, atol=1e-5)
            # IDs may tie on repeated PQ codes, so compare sorted distance values.
            np.testing.assert_allclose(distances[i], np.sort(oracle)[:10], rtol=1e-5, atol=1e-5)
            self.assertEqual(len(np.unique(indices[i])), 10)

    def test_trained_pq_runs_existing_benchmark(self):
        model = self.make_model()
        codes = model.encode(self.database)
        exact_distances = ((self.queries[:, None, :] - self.database[None, :, :])**2).sum(2)
        truth = np.argsort(exact_distances, axis=1)[:, :10]
        row = benchmark_adc(codes, model.centroids, self.queries, truth, k=10, repeat=1)
        self.assertGreaterEqual(row['recall_at_k'], 0.0)
        self.assertLessEqual(row['recall_at_k'], 1.0)
        self.assertEqual(row['total_bytes'], codes.nbytes + model.centroids.nbytes)
        self.assertGreaterEqual(row['query_time_s'], 0.0)

    def test_full_uint8_codebook(self):
        # With K=N distinct training rows, initialization includes every center.
        train = np.arange(256, dtype=np.float32)[:, None]
        model = ProductQuantizer(m=1, k=256, max_iter=2).fit(train)
        codes = model.encode(train)
        self.assertEqual(codes.dtype, np.uint8)
        self.assertEqual(int(codes.max()), 255)
        np.testing.assert_array_equal(model.reconstruct(codes), train)

    def test_empty_inputs_and_not_fitted(self):
        unfitted = ProductQuantizer(m=4, k=8)
        with self.assertRaises(RuntimeError):
            unfitted.encode(self.database)
        with self.assertRaises(RuntimeError):
            unfitted.reconstruct(np.zeros((1, 4), dtype=np.uint8))
        model = self.make_model()
        codes = model.encode(np.empty((0, 8)))
        self.assertEqual(codes.shape, (0, 4))
        self.assertEqual(model.reconstruct(codes).shape, (0, 8))

    def test_bad_shapes_values_and_codes(self):
        with self.assertRaises(ValueError):
            ProductQuantizer(m=3, k=8).fit(self.train)
        for bad in [np.ones(8), np.empty((0, 8)), np.full((10, 8), np.nan)]:
            with self.assertRaises(ValueError):
                ProductQuantizer(m=4, k=8).fit(bad)
        with self.assertRaises(ValueError):
            ProductQuantizer(m=4, k=81).fit(self.train)
        model = self.make_model()
        for bad in [np.ones((2, 7)), np.full((2, 8), np.inf)]:
            with self.assertRaises(ValueError):
                model.encode(bad)
        for bad in [np.zeros((2, 3), dtype=int), np.zeros((2, 4), dtype=float),
                    np.full((2, 4), -1, dtype=int), np.full((2, 4), 8, dtype=int)]:
            with self.assertRaises(ValueError):
                model.reconstruct(bad)

    def test_invalid_parameters(self):
        for kwargs in [dict(m=0), dict(m=4, k=0), dict(m=4, k=257),
                       dict(m=4, k=8, batch_size=0), dict(m=4, k=8, max_iter=0)]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ProductQuantizer(**kwargs).fit(self.train)


if __name__ == '__main__':
    unittest.main()
