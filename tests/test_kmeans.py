"""Independent correctness checks for NumPy k-means.

Run: python -m unittest tests.test_kmeans -v
"""
import unittest

import numpy as np

from src.kmeans import KMeans, assign_clusters, fit_kmeans, k_means_plus_plus_init, kmeans


def direct_squared_distances(data, centers):
    """Small float64 oracle using subtraction rather than the norm identity."""
    return np.array([
        [sum((float(x) - float(c)) ** 2 for x, c in zip(row, center))
         for center in centers]
        for row in data
    ])


class TestKMeans(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.data = np.vstack([
            rng.normal((-8, -8), 0.2, size=(25, 2)),
            rng.normal((8, 8), 0.2, size=(25, 2)),
        ]).astype(np.float32)

    def test_recovers_separated_cluster_means(self):
        model = KMeans(2, seed=7, tol=1e-6).fit(self.data)
        ordered = model.centroids[np.argsort(model.centroids[:, 0])]
        expected = np.array([self.data[:25].mean(0), self.data[25:].mean(0)])
        np.testing.assert_allclose(ordered, expected, atol=2e-6)
        self.assertEqual(model.centroids.dtype, np.float32)
        self.assertEqual(model.labels_.shape, (50,))
        self.assertTrue(np.issubdtype(model.labels_.dtype, np.integer))

    def test_assignments_and_inertia_match_scalar_oracle(self):
        model = KMeans(4, seed=2, max_iter=8).fit(self.data)
        reference = direct_squared_distances(self.data, model.centroids)
        expected_labels = reference.argmin(axis=1)
        np.testing.assert_array_equal(model.labels_, expected_labels)
        np.testing.assert_array_equal(model.predict(self.data), expected_labels)
        expected_inertia = reference[np.arange(len(self.data)), expected_labels].sum()
        np.testing.assert_allclose(model.inertia_, expected_inertia, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(model.inertia_history_[-1], model.inertia_, rtol=1e-6)

    def test_lloyd_objective_does_not_increase(self):
        data = np.random.default_rng(8).normal(size=(91, 4)).astype(np.float32)
        model = KMeans(5, seed=3, max_iter=20, tol=0).fit(data)
        history = np.asarray(model.inertia_history_)
        self.assertGreaterEqual(len(history), 2)
        self.assertTrue(np.all(np.diff(history) <= 1e-5 * np.maximum(1.0, history[:-1])))
        self.assertGreaterEqual(model.n_iter_, 1)
        self.assertLessEqual(model.n_iter_, 20)

    def test_one_center_is_mean(self):
        model = KMeans(1, seed=4).fit(self.data)
        np.testing.assert_allclose(model.centroids[0], self.data.mean(0), atol=2e-6)
        np.testing.assert_array_equal(model.labels_, np.zeros(len(self.data), dtype=int))

    def test_functional_kmeans_applies_update_before_stopping(self):
        data = np.array([[100000.0], [100001.0]])
        for tol in (1e-4, 1.0):
            with self.subTest(tol=tol):
                centers, labels, inertia = kmeans(data, 1, tol=tol)
                np.testing.assert_array_equal(centers, [[100000.5]])
                np.testing.assert_array_equal(labels, [0, 0])
                self.assertEqual(inertia, 0.5)

    def test_assign_clusters_avoids_overflow_and_cancellation(self):
        np.testing.assert_array_equal(
            assign_clusters(np.array([[0]], dtype=np.uint8),
                            np.array([[16], [1]], dtype=np.uint8)), [1])
        centers = np.array([[1e12], [0.0], [1.0]])
        data = np.array([[1.0], [0.0], [1e12]])
        np.testing.assert_array_equal(assign_clusters(data, centers, batch_size=1), [2, 1, 0])

    def test_duplicate_data_empty_clusters_and_ties(self):
        data = np.tile(np.array([[3.0, -4.0]], dtype=np.float32), (10, 1))
        model = KMeans(4, seed=3, max_iter=10).fit(data)
        self.assertTrue(np.isfinite(model.centroids).all())
        np.testing.assert_array_equal(model.centroids, np.tile(data[0], (4, 1)))
        np.testing.assert_array_equal(model.predict(data), np.zeros(10, dtype=int))
        self.assertEqual(model.inertia_, 0.0)

    def test_reproducibility_and_chunk_sizes(self):
        a = KMeans(3, seed=21, batch_size=7).fit(self.data)
        b = KMeans(3, seed=21, batch_size=7).fit(self.data)
        c = KMeans(3, seed=21, batch_size=1000).fit(self.data)
        np.testing.assert_array_equal(a.centroids, b.centroids)
        np.testing.assert_array_equal(a.labels_, b.labels_)
        np.testing.assert_allclose(a.centroids, c.centroids, atol=1e-6)
        np.testing.assert_array_equal(a.labels_, c.labels_)

    def test_kmeans_plus_plus_samples_reproducibly(self):
        centers = k_means_plus_plus_init(self.data, 4, seed=12)
        self.assertEqual(centers.shape, (4, 2))
        self.assertEqual(centers.dtype, np.float32)
        np.testing.assert_array_equal(centers, k_means_plus_plus_init(self.data, 4, seed=12))
        for center in centers:
            self.assertTrue(np.any(np.all(self.data == center, axis=1)))
        self.assertEqual(len(np.unique(centers, axis=0)), 4)

    def test_random_initialization_and_function_api(self):
        centers = fit_kmeans(self.data, 2, seed=9, init='random', max_iter=10)
        model = KMeans(2, seed=9, init='random', max_iter=10).fit(self.data)
        np.testing.assert_array_equal(centers, model.centroids)

    def test_maximum_iterations(self):
        model = KMeans(4, max_iter=1, seed=2, tol=0).fit(self.data)
        self.assertEqual(model.n_iter_, 1)
        expected = direct_squared_distances(self.data, model.centroids).argmin(axis=1)
        np.testing.assert_array_equal(model.labels_, expected)

    def test_predict_empty_and_not_fitted(self):
        with self.assertRaises(RuntimeError):
            KMeans(2).predict(self.data)
        model = KMeans(2).fit(self.data)
        self.assertEqual(model.predict(np.empty((0, 2))).shape, (0,))
        with self.assertRaises(ValueError):
            model.predict(np.zeros((2, 3)))

    def test_rejects_invalid_training_data(self):
        bad_arrays = [np.zeros((0, 2)), np.zeros((2, 0)), np.ones(3),
                      np.array([[np.nan, 1], [0, 0]]),
                      np.array([[np.inf, 1], [0, 0]])]
        for data in bad_arrays:
            with self.subTest(shape=data.shape):
                with self.assertRaises(ValueError):
                    KMeans(2).fit(data)
        with self.assertRaises(ValueError):
            KMeans(51).fit(self.data)

    def test_rejects_invalid_parameters(self):
        for kwargs in [dict(n_clusters=0), dict(n_clusters=2, max_iter=0),
                       dict(n_clusters=2, tol=-1), dict(n_clusters=2, batch_size=0),
                       dict(n_clusters=2, init='invalid')]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    KMeans(**kwargs).fit(self.data)


if __name__ == '__main__':
    unittest.main()
