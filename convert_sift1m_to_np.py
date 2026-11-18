from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


data_dir = Path(__file__).resolve().parent / "data"

# Load the already downloaded dataset as NumPy arrays.
database, test = tfds.load(
    "sift1m",
    split=["database", "test"],
    data_dir=str(data_dir),
    batch_size=-1,
    download=False,
)
database = tfds.as_numpy(database)
test = tfds.as_numpy(test)

# Keep rows in index order so ground-truth neighbors match database rows.
database_order = np.argsort(database["index"])
test_order = np.argsort(test["index"])

np.save(data_dir / "sift1m_database.npy", database["embedding"][database_order])
np.save(data_dir / "sift1m_queries.npy", test["embedding"][test_order])
np.save(data_dir / "sift1m_ground_truth.npy", test["neighbors"]["index"][test_order])
np.save(
    data_dir / "sift1m_ground_truth_distances.npy",
    test["neighbors"]["distance"][test_order],
)

print("Saved database, queries, and ground truth as NumPy files in", data_dir)
