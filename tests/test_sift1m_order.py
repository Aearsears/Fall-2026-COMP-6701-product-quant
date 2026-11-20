"""Run with: python -m unittest test_sift1m_order -v

Uses the prepared local dataset and converted .npy files; never downloads data.
Reads in batches and memory-maps NumPy files instead of loading them in full.
"""
from pathlib import Path
import unittest

import numpy as np

try:
    import tensorflow_datasets as tfds
except ModuleNotFoundError:
    tfds = None


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@unittest.skipUnless(
    tfds is not None and DATA_DIR.is_dir(), "prepare data/ and tfds first")
class TestSift1mOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = tfds.builder("sift1m", data_dir=str(DATA_DIR))

    def batches(self, split):
        dataset = self.builder.as_dataset(
            split=split,
            batch_size=4096,
            shuffle_files=False,
            read_config=tfds.ReadConfig(interleave_cycle_length=1),
        )
        return tfds.as_numpy(dataset)

    def test_downloaded_split_order(self):
        """Check every original index in sequential shard-reading order."""
        for split in ("database", "test"):
            with self.subTest(split=split):
                offset = 0
                for batch in self.batches(split):
                    indices = batch["index"]
                    np.testing.assert_array_equal(
                        indices, np.arange(offset, offset + len(indices)),
                        err_msg=f"{split} is not in index order at row {offset}",
                    )
                    offset += len(indices)
                self.assertEqual(offset, self.builder.info.splits[split].num_examples)

    def test_numpy_rows_and_ground_truth_match_source(self):
        """Check all converted vectors and neighbor references against TFDS."""
        database = np.load(DATA_DIR / "sift1m_database.npy", mmap_mode="r")
        queries = np.load(DATA_DIR / "sift1m_queries.npy", mmap_mode="r")
        neighbors = np.load(DATA_DIR / "sift1m_ground_truth.npy", mmap_mode="r")
        distances = np.load(DATA_DIR / "sift1m_ground_truth_distances.npy", mmap_mode="r")

        for split, vectors in (("database", database), ("test", queries)):
            with self.subTest(split=split):
                count = self.builder.info.splits[split].num_examples
                self.assertEqual(vectors.shape, (count, 128))
                seen = np.zeros(count, dtype=bool)
                for batch in self.batches(split):
                    indices = batch["index"]
                    self.assertTrue(((indices >= 0) & (indices < count)).all())
                    self.assertEqual(len(np.unique(indices)), len(indices))
                    self.assertFalse(seen[indices].any(), "Duplicate source indices")
                    seen[indices] = True
                    np.testing.assert_array_equal(vectors[indices], batch["embedding"])

                    if split == "test":
                        expected = batch["neighbors"]
                        np.testing.assert_array_equal(neighbors[indices], expected["index"])
                        np.testing.assert_array_equal(distances[indices], expected["distance"])
                        self.assertTrue(
                            ((expected["index"] >= 0) &
                             (expected["index"] < len(database))).all(),
                            "Neighbor index outside database",
                        )
                self.assertTrue(seen.all(), "Missing source indices")

        self.assertEqual(neighbors.shape, (len(queries), 100))
        self.assertEqual(distances.shape, neighbors.shape)


if __name__ == "__main__":
    unittest.main()
