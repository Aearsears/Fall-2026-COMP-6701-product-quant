import unittest

import numpy as np

from src.kmeans import kmeans


class TestKMeans(unittest.TestCase):
    def test_convergence_applies_last_update(self):
        centers, labels, inertia = kmeans(np.array([[0.0], [2.0]]), 1, tol=10)
        np.testing.assert_array_equal(centers, [[1.0]])
        np.testing.assert_array_equal(labels, [0, 0])
        self.assertEqual(inertia, 2.0)

    def test_labels_and_inertia_match_returned_centers(self):
        data = np.random.default_rng(42).normal(size=(20, 3))
        centers, labels, inertia = kmeans(data, 3, max_iter=1)
        distances = ((data[:, None] - centers) ** 2).sum(axis=2)
        np.testing.assert_array_equal(labels, distances.argmin(axis=1))
        self.assertAlmostEqual(inertia, distances.min(axis=1).sum())
