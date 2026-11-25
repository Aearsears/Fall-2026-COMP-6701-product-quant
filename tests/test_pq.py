import unittest

import numpy as np

from src.adc import reconstruct
from src.product_quantization import encode_pq, train_pq


class TestProductQuantization(unittest.TestCase):
    def test_trained_subspaces_round_trip_through_adc(self):
        training = np.array([[0, 100], [2, 104], [10, 200], [12, 204]])
        centroids = train_pq(training, m=2, kstar=2, random_state=42)
        self.assertEqual(centroids.shape, (2, 2, 1))
        self.assertEqual(centroids.dtype, np.float32)
        np.testing.assert_array_equal(centroids, train_pq(training, 2, 2, random_state=42))
        database = np.array([[1, 202], [11, 102]])
        codes = encode_pq(database, centroids)
        self.assertEqual(codes.dtype, np.uint8)
        np.testing.assert_array_equal(reconstruct(codes, centroids), database)

    def test_encoding_uses_wider_codes_when_needed(self):
        centroids = np.arange(257).reshape(1, 257, 1)
        for kstar, dtype in ((256, np.uint8), (257, np.uint16)):
            codes = encode_pq([[kstar - 1]], centroids[:, :kstar])
            self.assertEqual(codes.dtype, dtype)
            self.assertEqual(codes[0, 0], kstar - 1)
